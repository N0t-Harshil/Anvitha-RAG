from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import faiss
import networkx as nx
import ollama
from rank_bm25 import BM25Okapi


DEFAULT_CONFIG = {
    "models": {
        "router": "phi3:3.8b",
        "workers": "qwen2.5:7b",
        "synthesizer": "qwen2.5:7b",
        "synthesizer_fallback": "phi3:3.8b",
        "embedder": "nomic-embed-text",
        "vision": "llava:7b",
    },
    "parallel": {
        "max_workers": 1,
        "worker_timeout": 30,
    },
    "retrieval": {
        "top_k_semantic": 10,
        "top_k_structure": 5,
        "top_k_graph": 5,
        "weights": {"semantic": 0.6, "bm25": 0.25, "graph": 0.15},
        "max_per_file": 2,
        "max_per_paragraph": 2,
        "max_per_page": 3,
        "enable_graph": False,
        "strict_mode": True,
        "answer_style": "concise",
        "map_reduce_threshold": 12,
    },
    "learning": {
        "positive_boost": 1.15,
        "negative_penalty": 0.85,
        "max_weight": 2.0,
        "min_weight": 0.3,
        "query_clusters": 50,
        "weight_decay": 0.99,
    },
    "emergent": {
        "min_cluster_size": 5,
        "discovery_frequency": 100,
        "resolution": 1.0,
        "prune_days": 30,
    },
    "history": {"max_turns": 20, "retrieval_turns": 3},
    "cache": {"max_entries": 50},
    "timeouts": {"model_seconds": 180},
    "ui": {
        "port": 7860,
        "share": False,
        "theme": "default",
    },
}

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "than", "to", "of", "in",
    "on", "for", "with", "by", "as", "is", "are", "was", "were", "be", "been",
    "it", "this", "that", "these", "those", "at", "from", "into", "over", "under",
    "about", "we", "you", "they", "he", "she", "i", "me", "my", "our", "your",
}


@dataclass
class Chunk:
    chunk_id: int
    chunk_type: str
    text: str
    score: float
    meta: Dict[str, object]


class BrainRAG:
    def __init__(self, config_path: str = "config.json", data_dir: str = "data") -> None:
        self.data_dir = Path(data_dir)
        self.db_path = self.data_dir / "anvitha.db"
        self.config_path = Path(config_path)

        self.config = self._load_config()
        self.models = self.config["models"]
        self.hardware = {"gpu": False, "gpu_count": 0}
        self._detect_hardware()
        self._auto_select_models()

        self.conn: Optional[sqlite3.Connection] = None
        self.sent_index: Optional[faiss.Index] = None
        self.para_index: Optional[faiss.Index] = None

        self.pathway_weights: Dict[str, float] = {}
        self.concept_graph: nx.Graph = nx.Graph()
        self.emergent_topics: List[Dict[str, object]] = []

        self._bm25: Optional[BM25Okapi] = None
        self._para_ids: List[int] = []
        self._para_texts: List[str] = []

        self._sent_ids: Optional[np.ndarray] = None
        self._sent_vectors: Optional[np.ndarray] = None
        self._sent_vectors_by_id: Dict[int, np.ndarray] = {}

        self._para_ids_vec: Optional[np.ndarray] = None
        self._para_vectors: Optional[np.ndarray] = None

        self._sentence_file_cache: Dict[int, int] = {}
        self._paragraph_file_cache: Dict[int, int] = {}
        self._file_meta_cache: Dict[int, Dict[str, object]] = {}

        self.query_embeddings: Optional[np.ndarray] = None
        self.query_count: int = 0

        self.last_context: Optional[Dict[str, object]] = None
        self.last_debug: Dict[str, object] = {}
        self.last_chunks: List[Chunk] = []
        self.metrics: Dict[str, float] = {
            "queries": 0,
            "cache_hits": 0,
            "avg_latency_ms": 0.0,
            "last_latency_ms": 0.0,
        }
        self._last_decay: Optional[str] = None

        self._hash_bits: Optional[int] = None
        self._hash_matrix: Optional[np.ndarray] = None

        self.session_id: Optional[str] = None
        self._cache: Dict[str, Dict[str, object]] = {}

        self._initialized = False

    def _load_config(self) -> Dict[str, object]:
        def _merge(base: Dict[str, object], override: Dict[str, object]) -> Dict[str, object]:
            result = dict(base)
            for key, value in override.items():
                if isinstance(value, dict) and isinstance(result.get(key), dict):
                    result[key] = _merge(result[key], value)
                else:
                    result[key] = value
            return result

        if self.config_path.exists():
            try:
                user_cfg = json.loads(self.config_path.read_text())
            except Exception:
                user_cfg = {}
            return _merge(DEFAULT_CONFIG, user_cfg)
        return DEFAULT_CONFIG.copy()

    async def initialize(self) -> None:
        if self._initialized:
            return
        if not self.db_path.exists():
            try:
                import anvitha_setup_db

                anvitha_setup_db.main()
            except Exception as exc:
                raise FileNotFoundError(
                    "Database not found. Run anvitha_setup_db.py first."
                ) from exc

        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

        self._load_state()
        self._load_indices()
        self._load_vectors()
        self._load_bm25()
        self._ensure_session()

        self._initialized = True

    def _load_state(self) -> None:
        weights_state = self._load_json(self.data_dir / "pathway_weights.json", {})
        if "sessions" in weights_state:
            self.pathway_weights = weights_state.get("sessions", {})
            self._last_decay = weights_state.get("last_decay")
        else:
            self.pathway_weights = {"global": weights_state}
            self._last_decay = None

        graph_data = self._load_json(self.data_dir / "concept_graph.json", {"edges": []})
        self.concept_graph = nx.Graph()
        for edge in graph_data.get("edges", []):
            self.concept_graph.add_edge(edge[0], edge[1], weight=edge[2])

        topics_data = self._load_json(self.data_dir / "emergent_topics.json", {"topics": []})
        self.emergent_topics = topics_data.get("topics", [])

        state = self._load_json(self.data_dir / "query_state.json", {"query_count": 0})
        self.query_count = int(state.get("query_count", 0))

        query_emb_path = self.data_dir / "query_embeddings.npy"
        if query_emb_path.exists():
            self.query_embeddings = np.load(query_emb_path)

        self._apply_weight_decay_if_needed()

    def _load_indices(self) -> None:
        sent_path = self.data_dir / "sent_index.faiss"
        para_path = self.data_dir / "para_index.faiss"
        if sent_path.exists():
            self.sent_index = faiss.read_index(str(sent_path))
        if para_path.exists():
            self.para_index = faiss.read_index(str(para_path))

    def _load_vectors(self) -> None:
        sent_ids_path = self.data_dir / "sent_ids.npy"
        sent_vecs_path = self.data_dir / "sent_vectors.npy"
        if sent_ids_path.exists() and sent_vecs_path.exists():
            self._sent_ids = np.load(sent_ids_path)
            self._sent_vectors = np.load(sent_vecs_path)
            for idx, sent_id in enumerate(self._sent_ids.tolist()):
                self._sent_vectors_by_id[int(sent_id)] = self._sent_vectors[idx]

        para_ids_path = self.data_dir / "para_ids.npy"
        para_vecs_path = self.data_dir / "para_vectors.npy"
        if para_ids_path.exists() and para_vecs_path.exists():
            self._para_ids_vec = np.load(para_ids_path)
            self._para_vectors = np.load(para_vecs_path)

    def _load_bm25(self) -> None:
        if self.conn is None:
            return
        rows = self.conn.execute("SELECT id, text FROM paragraphs").fetchall()
        self._para_ids = [int(row["id"]) for row in rows]
        self._para_texts = [row["text"] for row in rows]
        tokenized = [self._tokenize(t) for t in self._para_texts]
        if tokenized:
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._bm25 = None

    async def ingest_pdf(
        self,
        pdf_path: str,
        doc_type: str = "pdf",
        tags: str = "",
        quality_score: float = 0.5,
        flags: Optional[Dict[str, bool]] = None,
    ) -> int:
        await self.initialize()
        from PyPDF2 import PdfReader

        if self.conn is None:
            raise RuntimeError("Database connection is not initialized.")

        pdf_path = os.path.abspath(pdf_path)
        reader = PdfReader(pdf_path)
        total_pages = len(reader.pages)
        filename = os.path.basename(pdf_path)
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        flags = flags or {}

        cur = self.conn.execute(
            "INSERT INTO files (filename, uploaded_at, total_pages, total_sentences, total_paragraphs, doc_type, tags, quality_score, flag_low_quality, flag_outdated, flag_primary_source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                filename,
                timestamp,
                total_pages,
                0,
                0,
                doc_type,
                tags,
                float(quality_score),
                1 if flags.get("low_quality") else 0,
                1 if flags.get("outdated") else 0,
                1 if flags.get("primary_source") else 0,
            ),
        )
        file_id = int(cur.lastrowid)
        self.conn.commit()

        self._render_pages(pdf_path, file_id)

        sent_ids: List[int] = []
        sent_texts: List[str] = []
        para_ids: List[int] = []
        para_texts: List[str] = []
        total_sentences = 0
        total_paragraphs = 0

        page_texts = self._extract_page_texts(reader)
        cleaned_pages = self._clean_pages(page_texts)

        for page_num, page_text in enumerate(cleaned_pages, start=1):
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page_text) if p.strip()]
            headings = self._extract_headings(paragraphs)
            for heading in headings:
                self.conn.execute(
                    "INSERT INTO structure_nodes (file_id, node_type, title, page_num, parent_id) VALUES (?, ?, ?, ?, ?)",
                    (file_id, "section", heading[:200], page_num, None),
                )

            windows = self._build_paragraph_windows(paragraphs)
            for window_text in windows:
                cur = self.conn.execute(
                    "INSERT INTO paragraphs (file_id, page_num, text, embedding_idx) VALUES (?, ?, ?, ?)",
                    (file_id, page_num, window_text, -1),
                )
                paragraph_id = int(cur.lastrowid)
                para_ids.append(paragraph_id)
                para_texts.append(window_text)
                total_paragraphs += 1

                sentences = self._bundle_short_sentences(self._split_sentences(window_text))
                for sentence in sentences:
                    cur = self.conn.execute(
                        "INSERT INTO sentences (file_id, page_num, paragraph_id, text, embedding_idx) VALUES (?, ?, ?, ?, ?)",
                        (file_id, page_num, paragraph_id, sentence, -1),
                    )
                    sentence_id = int(cur.lastrowid)
                    sent_ids.append(sentence_id)
                    sent_texts.append(sentence)
                    total_sentences += 1

            self.conn.execute(
                "INSERT INTO structure_nodes (file_id, node_type, title, page_num, parent_id) VALUES (?, ?, ?, ?, ?)",
                (file_id, "page", f"Page {page_num}", page_num, None),
            )

        self.conn.execute(
            "UPDATE files SET total_sentences = ?, total_paragraphs = ? WHERE id = ?",
            (total_sentences, total_paragraphs, file_id),
        )
        self.conn.commit()

        print(f"Embedding sentences: {len(sent_texts)}")
        sent_vectors = await self._embed_texts(sent_texts)
        for sentence_id, vec in zip(sent_ids, sent_vectors):
            self._ensure_sent_index(vec.shape[0])
            self.sent_index.add_with_ids(vec.reshape(1, -1), np.array([sentence_id], dtype=np.int64))
            self._add_sentence_vector(sentence_id, vec)

        print(f"Embedding paragraphs: {len(para_texts)}")
        para_vectors = await self._embed_texts(para_texts)
        for paragraph_id, vec in zip(para_ids, para_vectors):
            self._ensure_para_index(vec.shape[0])
            self.para_index.add_with_ids(vec.reshape(1, -1), np.array([paragraph_id], dtype=np.int64))
            self._add_paragraph_vector(paragraph_id, vec)

        self.conn.executemany(
            "UPDATE sentences SET embedding_idx = ? WHERE id = ?",
            [(sid, sid) for sid in sent_ids],
        )
        self.conn.executemany(
            "UPDATE paragraphs SET embedding_idx = ? WHERE id = ?",
            [(pid, pid) for pid in para_ids],
        )
        self.conn.commit()

        self._save_indices()
        self._save_vectors()
        self._load_bm25()

        print(f"Ingested {filename} as file_id={file_id}")
        return file_id

    async def query(
        self,
        query_text: str,
        user_feedback: Optional[float] = None,
        filters: Optional[Dict[str, object]] = None,
    ) -> str:
        await self.initialize()
        if not query_text.strip():
            return "Please provide a query."

        start_time = time.time()
        filters = self._normalize_filters(filters)

        history = self.get_history(limit=int(self.config["history"]["max_turns"]))
        retrieval_text = self._build_retrieval_text(query_text, history)

        query_emb = await self._embed(retrieval_text)
        cluster_id = self._cluster_query(query_emb)

        route = await self._route(query_text)
        use_semantic = route.get("semantic", True)
        use_structure = route.get("structure", True)
        use_graph = route.get("graph", False) and bool(self.config["retrieval"]["enable_graph"])

        weights = self._compute_weights(query_text)
        if not use_semantic:
            weights["semantic"] = 0.0
        if not use_structure:
            weights["bm25"] = 0.0
        if not use_graph:
            weights["graph"] = 0.0

        cache_key = self._cache_key(retrieval_text, filters, weights)
        cached = self._cache_get(cache_key)
        if cached:
            chunks = cached["chunks"]
            self.metrics["cache_hits"] += 1
        else:
            tasks = []
            if weights["semantic"] > 0:
                tasks.append(self._search_semantic(query_emb, cluster_id, filters))
            if weights["bm25"] > 0:
                tasks.append(self._search_structure(retrieval_text, filters))
            if weights["graph"] > 0:
                tasks.append(self._search_graph(query_emb, filters))

            results = await asyncio.gather(*tasks) if tasks else []
            chunks = self._combine_results(results, weights)
            chunks = self._add_emergent_topics(query_emb, chunks, filters)
            chunks = self._merge_chunks(chunks)
            chunks = self._diversity_rerank(chunks)
            self._cache_set(cache_key, {"chunks": chunks})

        chunks.sort(key=lambda c: c.score, reverse=True)
        top_k = max(1, int(self.config["retrieval"]["top_k_semantic"]))
        top_chunks = chunks[:top_k]
        self.last_chunks = top_chunks

        answer, drafts = await self._generate_answer(query_text, top_chunks, history)

        query_emb_idx = self._append_query_embedding(query_emb)
        retrieved_chunks = [self._format_citation(c) for c in top_chunks]
        latency_ms = (time.time() - start_time) * 1000.0
        query_log_id = self._insert_query_log(query_text, query_emb_idx, retrieved_chunks, user_feedback, latency_ms)

        self._update_concept_graph([c.chunk_id for c in top_chunks if c.chunk_type == "sentence"])
        self._save_graph()

        self.query_count += 1
        self._save_query_state()

        if self.query_count % self.config["emergent"]["discovery_frequency"] == 0:
            self.discover_emergent_topics(self.config["emergent"]["min_cluster_size"])

        if user_feedback is not None:
            self._apply_feedback(cluster_id, [c.chunk_id for c in top_chunks], user_feedback)
            self._save_weights()

        conversation_id = self._append_conversation(query_text, retrieved_chunks, drafts, answer)

        self.last_context = {
            "query_log_id": query_log_id,
            "conversation_id": conversation_id,
            "cluster_id": cluster_id,
            "chunk_ids": [c.chunk_id for c in top_chunks],
        }

        self._update_metrics(latency_ms)
        self.last_debug = {
            "route": route,
            "weights": weights,
            "chunk_count": len(top_chunks),
            "cache_hit": cached is not None,
        }

        if not top_chunks:
            return self._no_results_message(query_text)

        return answer

    def record_feedback(self, score: float) -> None:
        if not self.last_context:
            return
        cluster_id = int(self.last_context.get("cluster_id", 0))
        chunk_ids = self.last_context.get("chunk_ids", [])
        self._apply_feedback(cluster_id, chunk_ids, score)
        self._save_weights()

        query_log_id = self.last_context.get("query_log_id")
        if query_log_id and self.conn is not None:
            self.conn.execute(
                "UPDATE query_log SET user_feedback = ? WHERE id = ?",
                (float(score), int(query_log_id)),
            )
            self.conn.commit()

        conversation_id = self.last_context.get("conversation_id")
        if conversation_id and self.conn is not None:
            self.conn.execute(
                "UPDATE conversations SET feedback = ? WHERE id = ?",
                (float(score), int(conversation_id)),
            )
            self.conn.commit()

    def create_session(self, name: Optional[str] = None) -> str:
        if self.conn is None:
            raise RuntimeError("Database not initialized.")
        session_id = str(uuid.uuid4())
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        session_name = name or f"Session {now}"
        self.conn.execute(
            "INSERT INTO sessions (session_id, name, created_at, last_used) VALUES (?, ?, ?, ?)",
            (session_id, session_name, now, now),
        )
        self.conn.commit()
        self.session_id = session_id
        return session_id

    def set_session(self, session_id: str) -> None:
        if self.conn is None:
            raise RuntimeError("Database not initialized.")
        row = self.conn.execute(
            "SELECT session_id FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            raise ValueError("Session not found.")
        self.session_id = session_id

    def list_sessions(self) -> List[Dict[str, object]]:
        if self.conn is None:
            return []
        rows = self.conn.execute(
            "SELECT session_id, name, created_at, last_used FROM sessions ORDER BY last_used DESC"
        ).fetchall()
        return [
            {
                "session_id": row["session_id"],
                "name": row["name"],
                "created_at": row["created_at"],
                "last_used": row["last_used"],
            }
            for row in rows
        ]

    def get_history(self, limit: int = 20) -> List[Dict[str, object]]:
        if self.conn is None or self.session_id is None:
            return []
        rows = self.conn.execute(
            "SELECT timestamp, user_query, final_answer FROM conversations WHERE session_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (self.session_id, int(limit)),
        ).fetchall()
        history = [
            {"timestamp": row["timestamp"], "user_query": row["user_query"], "answer": row["final_answer"]}
            for row in rows
        ]
        return list(reversed(history))

    def _append_conversation(
        self,
        user_query: str,
        retrieved_chunks: List[str],
        drafts: List[str],
        final_answer: str,
    ) -> Optional[int]:
        if self.conn is None or self.session_id is None:
            return None
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        draft_values = drafts + [""] * (5 - len(drafts))
        cur = self.conn.execute(
            "INSERT INTO conversations (session_id, timestamp, user_query, retrieved_chunks, draft1, draft2, draft3, draft4, draft5, final_answer, feedback) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                self.session_id,
                now,
                user_query,
                json.dumps(retrieved_chunks),
                draft_values[0],
                draft_values[1],
                draft_values[2],
                draft_values[3],
                draft_values[4],
                final_answer,
                None,
            ),
        )
        self.conn.execute(
            "UPDATE sessions SET last_used = ? WHERE session_id = ?",
            (now, self.session_id),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def _ensure_session(self) -> None:
        if self.conn is None:
            return
        row = self.conn.execute("SELECT session_id FROM sessions ORDER BY last_used DESC LIMIT 1").fetchone()
        if row:
            self.session_id = row["session_id"]
        else:
            self.create_session("Default Session")
    def list_files(self) -> List[Dict[str, object]]:
        if self.conn is None:
            return []
        rows = self.conn.execute(
            "SELECT id, filename, uploaded_at, total_pages, total_sentences, total_paragraphs, "
            "doc_type, tags, quality_score, flag_low_quality, flag_outdated, flag_primary_source "
            "FROM files ORDER BY id"
        ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "filename": row["filename"],
                "uploaded_at": row["uploaded_at"],
                "total_pages": int(row["total_pages"] or 0),
                "total_sentences": int(row["total_sentences"] or 0),
                "total_paragraphs": int(row["total_paragraphs"] or 0),
                "doc_type": row["doc_type"],
                "tags": row["tags"] or "",
                "quality_score": float(row["quality_score"] or 0.0),
                "flag_low_quality": int(row["flag_low_quality"] or 0),
                "flag_outdated": int(row["flag_outdated"] or 0),
                "flag_primary_source": int(row["flag_primary_source"] or 0),
            }
            for row in rows
        ]

    def list_topics(self) -> List[Dict[str, object]]:
        self._prune_topics()
        return [
            {
                "id": t.get("id"),
                "name": t.get("name"),
                "size": t.get("size"),
                "total_activation": t.get("total_activation"),
                "votes": t.get("votes", 0),
                "last_used": t.get("last_used"),
            }
            for t in self.emergent_topics
        ]

    def get_last_sources(self) -> List[Dict[str, object]]:
        sources = []
        for chunk in self.last_chunks:
            meta = dict(chunk.meta)
            meta["chunk_id"] = chunk.chunk_id
            meta["chunk_type"] = chunk.chunk_type
            meta["score"] = float(chunk.score)
            meta["preview"] = chunk.text[:300]
            sources.append(meta)
        return sources

    def vote_topic(self, topic_id: int, delta: int) -> None:
        for topic in self.emergent_topics:
            if int(topic.get("id", -1)) == int(topic_id):
                topic["votes"] = int(topic.get("votes", 0)) + int(delta)
                topic["last_used"] = time.strftime("%Y-%m-%d %H:%M:%S")
                break
        self._save_topics()

    def _prune_topics(self) -> None:
        prune_days = int(self.config["emergent"].get("prune_days", 30))
        cutoff = time.time() - prune_days * 86400
        kept = []
        for topic in self.emergent_topics:
            last_used = topic.get("last_used") or topic.get("created_at")
            if last_used:
                try:
                    ts = time.mktime(time.strptime(last_used, "%Y-%m-%d %H:%M:%S"))
                    if ts < cutoff:
                        continue
                except Exception:
                    pass
            kept.append(topic)
        if len(kept) != len(self.emergent_topics):
            self.emergent_topics = kept
            self._save_topics()

    def delete_files(self, file_ids: List[int]) -> None:
        if not file_ids:
            return
        if self.conn is None:
            raise RuntimeError("Database not initialized.")

        for file_id in file_ids:
            sentence_rows = self.conn.execute("SELECT id FROM sentences WHERE file_id = ?", (file_id,)).fetchall()
            paragraph_rows = self.conn.execute("SELECT id FROM paragraphs WHERE file_id = ?", (file_id,)).fetchall()

            sent_ids = [int(r["id"]) for r in sentence_rows]
            para_ids = [int(r["id"]) for r in paragraph_rows]

            if self.sent_index is not None and sent_ids:
                self.sent_index.remove_ids(np.array(sent_ids, dtype=np.int64))
            if self.para_index is not None and para_ids:
                self.para_index.remove_ids(np.array(para_ids, dtype=np.int64))

            self._remove_vectors(sent_ids, is_sentence=True)
            self._remove_vectors(para_ids, is_sentence=False)

            for sent_id in sent_ids:
                self._sentence_file_cache.pop(sent_id, None)
                self.concept_graph.remove_node(sent_id) if self.concept_graph.has_node(sent_id) else None
            for para_id in para_ids:
                self._paragraph_file_cache.pop(para_id, None)

            self.conn.execute("DELETE FROM sentences WHERE file_id = ?", (file_id,))
            self.conn.execute("DELETE FROM paragraphs WHERE file_id = ?", (file_id,))
            self.conn.execute("DELETE FROM structure_nodes WHERE file_id = ?", (file_id,))
            self.conn.execute("DELETE FROM files WHERE id = ?", (file_id,))

            pages_dir = self.data_dir / "pages" / f"file_{file_id}"
            if pages_dir.exists():
                for item in pages_dir.glob("*"):
                    try:
                        item.unlink()
                    except OSError:
                        pass
                try:
                    pages_dir.rmdir()
                except OSError:
                    pass

        self.conn.commit()
        self._save_indices()
        self._save_vectors()
        self._save_graph()
        self._load_bm25()

    def update_file_metadata(
        self,
        file_ids: List[int],
        doc_type: Optional[str] = None,
        tags: Optional[str] = None,
        quality_score: Optional[float] = None,
        flag_low_quality: Optional[bool] = None,
        flag_outdated: Optional[bool] = None,
        flag_primary_source: Optional[bool] = None,
    ) -> None:
        if not file_ids:
            return
        if self.conn is None:
            raise RuntimeError("Database not initialized.")

        updates = []
        params: List[object] = []
        if doc_type is not None:
            updates.append("doc_type = ?")
            params.append(doc_type)
        if tags is not None:
            updates.append("tags = ?")
            params.append(tags)
        if quality_score is not None:
            updates.append("quality_score = ?")
            params.append(float(quality_score))
        if flag_low_quality is not None:
            updates.append("flag_low_quality = ?")
            params.append(1 if flag_low_quality else 0)
        if flag_outdated is not None:
            updates.append("flag_outdated = ?")
            params.append(1 if flag_outdated else 0)
        if flag_primary_source is not None:
            updates.append("flag_primary_source = ?")
            params.append(1 if flag_primary_source else 0)

        if not updates:
            return
        placeholders = ",".join(["?"] * len(file_ids))
        sql = f"UPDATE files SET {', '.join(updates)} WHERE id IN ({placeholders})"
        self.conn.execute(sql, params + [int(fid) for fid in file_ids])
        self.conn.commit()
        for fid in file_ids:
            self._file_meta_cache.pop(int(fid), None)

    def list_models(self) -> List[str]:
        try:
            response = ollama.list()
            models = response.get("models", [])
            return [m.get("name") for m in models if m.get("name")]
        except Exception:
            return []

    def _has_model(self, name: str) -> bool:
        for m in self.list_models():
            if m == name:
                return True
        return False

    def update_runtime_options(self, options: Dict[str, object]) -> None:
        retrieval = self.config.get("retrieval", {})
        for key in ["top_k_semantic", "top_k_structure", "top_k_graph", "answer_style", "strict_mode", "enable_graph"]:
            if key in options:
                retrieval[key] = options[key]
        if "weights" in options:
            retrieval["weights"] = options["weights"]
        self.config["retrieval"] = retrieval

    def set_models(
        self,
        router: Optional[str] = None,
        synthesizer: Optional[str] = None,
        embedder: Optional[str] = None,
        vision: Optional[str] = None,
    ) -> None:
        if router:
            self.models["router"] = router
        if synthesizer:
            self.models["synthesizer"] = synthesizer
        if embedder:
            self.models["embedder"] = embedder
        if vision:
            self.models["vision"] = vision

    def _detect_hardware(self) -> None:
        gpu = False
        gpu_count = 0
        try:
            import torch

            if torch.cuda.is_available():
                gpu = True
                gpu_count = torch.cuda.device_count()
        except Exception:
            pass
        try:
            gpu_count = max(gpu_count, faiss.get_num_gpus())
            gpu = gpu_count > 0
        except Exception:
            pass
        self.hardware = {"gpu": gpu, "gpu_count": gpu_count}

    def _auto_select_models(self) -> None:
        if not self.hardware.get("gpu", False):
            # stay on CPU-friendly defaults
            if "synthesizer_fallback" not in self.models:
                self.models["synthesizer_fallback"] = "phi3:3.8b"
            return

        # GPU available: prefer larger synthesizer if present locally
        preferred = "qwen2.5:14b"
        if self._has_model(preferred):
            self.models["synthesizer_fallback"] = self.models.get("synthesizer", "qwen2.5:7b")
            self.models["synthesizer"] = preferred
        else:
            # keep current but ensure a fallback exists
            self.models["synthesizer_fallback"] = self.models.get("synthesizer_fallback", "qwen2.5:7b")

    def discover_emergent_topics(self, min_cluster_size: int = 5) -> List[Dict[str, object]]:
        topics: List[Dict[str, object]] = []
        if self.concept_graph.number_of_nodes() == 0:
            return topics

        now = time.strftime("%Y-%m-%d %H:%M:%S")
        communities = nx.algorithms.community.greedy_modularity_communities(self.concept_graph, weight="weight")
        for idx, community in enumerate(communities, start=1):
            if len(community) < min_cluster_size:
                continue
            chunk_ids = [int(n) for n in community]
            name = self._name_topic(chunk_ids, idx)
            embedding = self._average_embedding(chunk_ids)
            total_activation = self._community_activation(chunk_ids)

            topics.append({
                "id": idx,
                "name": name,
                "size": len(chunk_ids),
                "total_activation": float(total_activation),
                "chunk_ids": chunk_ids,
                "embedding": embedding.tolist() if embedding is not None else None,
                "votes": 0,
                "created_at": now,
                "last_used": now,
            })

        self.emergent_topics = topics
        self._save_topics()
        return topics

    def get_top_pathways(self, limit: int = 10) -> List[Dict[str, object]]:
        items = sorted(self.pathway_weights.items(), key=lambda x: x[1], reverse=True)[:limit]
        results = []
        for key, weight in items:
            cluster, chunk_id = key.split(":", 1)
            results.append({
                "query_cluster": int(cluster),
                "chunk_id": int(chunk_id),
                "weight": float(weight),
            })
        return results

    async def _search_semantic(
        self,
        query_emb: np.ndarray,
        cluster_id: int,
        filters: Optional[Dict[str, object]],
    ) -> List[Chunk]:
        if self.sent_index is None:
            return []
        top_k = int(self.config["retrieval"]["top_k_semantic"])
        search_k = top_k * 5 if filters else top_k
        scores, ids = self.sent_index.search(query_emb.reshape(1, -1), search_k)
        chunks: List[Chunk] = []
        for score, chunk_id in zip(scores[0], ids[0]):
            if chunk_id < 0:
                continue
            file_id = self._get_sentence_file_id(int(chunk_id))
            if file_id is None or not self._file_matches_filters(file_id, filters):
                continue
            weight = self._get_weight(cluster_id, int(chunk_id))
            final_score = float(score) * weight
            text = self._get_sentence_text(int(chunk_id))
            meta = self._get_sentence_meta(int(chunk_id))
            meta["score_semantic"] = float(score)
            chunks.append(Chunk(chunk_id=int(chunk_id), chunk_type="sentence", text=text, score=final_score, meta=meta))
            if len(chunks) >= top_k:
                break
        return chunks

    async def _search_structure(self, query_text: str, filters: Optional[Dict[str, object]]) -> List[Chunk]:
        if self._bm25 is None:
            return []
        top_k = int(self.config["retrieval"]["top_k_structure"])
        scores = self._bm25.get_scores(self._tokenize(query_text))
        if len(scores) == 0:
            return []
        search_k = top_k * 5 if filters else top_k
        top_idx = np.argsort(scores)[::-1][:search_k]
        chunks: List[Chunk] = []
        for idx in top_idx:
            para_id = self._para_ids[int(idx)]
            file_id = self._get_paragraph_file_id(int(para_id))
            if file_id is None or not self._file_matches_filters(file_id, filters):
                continue
            score = float(scores[int(idx)])
            text = self._get_paragraph_text(para_id)
            meta = self._get_paragraph_meta(int(para_id))
            meta["score_bm25"] = score
            chunks.append(Chunk(chunk_id=int(para_id), chunk_type="paragraph", text=text, score=score, meta=meta))
            if len(chunks) >= top_k:
                break
        return chunks

    async def _search_graph(self, query_emb: np.ndarray, filters: Optional[Dict[str, object]]) -> List[Chunk]:
        if self.concept_graph.number_of_nodes() == 0:
            return []
        top_k = int(self.config["retrieval"]["top_k_graph"])
        seed_chunks = await self._search_semantic(query_emb, self._cluster_query(query_emb), filters)
        neighbor_scores: Dict[int, float] = {}
        for chunk in seed_chunks:
            if chunk.chunk_id not in self.concept_graph:
                continue
            for neighbor, data in self.concept_graph[chunk.chunk_id].items():
                weight = float(data.get("weight", 1.0))
                neighbor_id = int(neighbor)
                file_id = self._get_sentence_file_id(neighbor_id)
                if file_id is None or not self._file_matches_filters(file_id, filters):
                    continue
                neighbor_scores[neighbor_id] = max(neighbor_scores.get(neighbor_id, 0.0), weight)

        sorted_neighbors = sorted(neighbor_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        chunks: List[Chunk] = []
        for chunk_id, score in sorted_neighbors:
            text = self._get_sentence_text(chunk_id)
            meta = self._get_sentence_meta(int(chunk_id))
            meta["score_graph"] = float(score)
            chunks.append(Chunk(chunk_id=chunk_id, chunk_type="sentence", text=text, score=float(score), meta=meta))
        return chunks

    def _merge_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        merged: Dict[Tuple[str, int], Chunk] = {}
        for chunk in chunks:
            key = (chunk.chunk_type, chunk.chunk_id)
            if key not in merged:
                merged[key] = chunk
            else:
                if merged[key].score < chunk.score:
                    merged[key].score = chunk.score
                merged[key].meta.update(chunk.meta)
        return list(merged.values())

    def _add_emergent_topics(
        self,
        query_emb: np.ndarray,
        chunks: List[Chunk],
        filters: Optional[Dict[str, object]],
    ) -> List[Chunk]:
        if not self.emergent_topics:
            return chunks
        for topic in self.emergent_topics:
            emb = topic.get("embedding")
            if emb is None:
                continue
            topic_vec = np.array(emb, dtype=np.float32)
            sim = float(np.dot(query_emb, topic_vec) / (np.linalg.norm(topic_vec) + 1e-8))
            if sim >= float(self.config["emergent"]["resolution"]):
                for chunk_id in topic.get("chunk_ids", []):
                    file_id = self._get_sentence_file_id(int(chunk_id))
                    if file_id is None or not self._file_matches_filters(file_id, filters):
                        continue
                    text = self._get_sentence_text(int(chunk_id))
                    votes = int(topic.get("votes", 0))
                    adjusted = sim * (1.0 + 0.1 * votes)
                    meta = self._get_sentence_meta(int(chunk_id))
                    meta["score_graph"] = adjusted
                    chunks.append(Chunk(chunk_id=int(chunk_id), chunk_type="sentence", text=text, score=adjusted, meta=meta))
                topic["last_used"] = time.strftime("%Y-%m-%d %H:%M:%S")
        return chunks

    async def _route(self, query_text: str) -> Dict[str, bool]:
        prompt = (
            "You are a router for a local RAG system.\n"
            "Decide which retrieval strategies to run for the query.\n"
            "Return JSON with keys: semantic, structure, graph.\n"
            "Only return JSON.\n\n"
            f"Query: {query_text}\n"
        )
        text = await self._call_generate(self.models["router"], prompt, temperature=0.0)
        try:
            data = json.loads(text)
            return {
                "semantic": bool(data.get("semantic", True)),
                "structure": bool(data.get("structure", True)),
                "graph": bool(data.get("graph", False)),
            }
        except json.JSONDecodeError:
            lower = text.lower()
            semantic = "semantic" in lower or "all" in lower
            structure = "structure" in lower or "all" in lower
            graph = "graph" in lower
            if not (semantic or structure or graph):
                return {"semantic": True, "structure": True, "graph": False}
            return {"semantic": semantic, "structure": structure, "graph": graph}

    async def _synthesize(
        self,
        query_text: str,
        context: str,
        history_text: str,
        answer_style: str,
        strict_mode: bool,
        fallback_model: Optional[str] = None,
    ) -> str:
        rules = "ONLY use provided chunks. If missing, say 'Not in your files.'" if strict_mode else "Prefer the provided chunks."
        prompt = (
            "You are a synthesis model. Use the context to answer the query.\n"
            "Cite sources as [FileID:page:score].\n"
            f"Rules: {rules}\n"
            f"Answer style: {answer_style}\n\n"
            f"History:\n{history_text}\n\n"
            f"Query: {query_text}\n\n"
            f"Context:\n{context}\n\n"
            "Answer:"
        )
        return await self._call_generate(
            self.models["synthesizer"],
            prompt,
            temperature=0.2,
            fallback_model=fallback_model,
        )

    async def _embed(self, text: str) -> np.ndarray:
        try:
            result = await self._call_embeddings(text)
        except Exception as exc:
            self._raise_ollama_error(exc, self.models["embedder"])
        vec = np.array(result["embedding"], dtype=np.float32)
        return self._normalize(vec)

    def _embed_sync(self, text: str) -> np.ndarray:
        try:
            result = ollama.embeddings(model=self.models["embedder"], prompt=text)
        except Exception as exc:
            self._raise_ollama_error(exc, self.models["embedder"])
        vec = np.array(result["embedding"], dtype=np.float32)
        return self._normalize(vec)

    async def _embed_texts(self, texts: Iterable[str]) -> List[np.ndarray]:
        vectors: List[np.ndarray] = []
        for text in texts:
            vectors.append(await self._embed(text))
        return vectors

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        if norm > 0:
            return vec / norm
        return vec

    def _normalize_filters(self, filters: Optional[Dict[str, object]]) -> Dict[str, object]:
        if not filters:
            return {}
        normalized = dict(filters)
        if normalized.get("file_ids"):
            normalized["file_ids"] = [int(i) for i in normalized["file_ids"]]
        if normalized.get("doc_types"):
            normalized["doc_types"] = [str(t) for t in normalized["doc_types"] if t]
        if normalized.get("tags"):
            normalized["tags"] = [str(t).strip() for t in normalized["tags"] if str(t).strip()]
        if normalized.get("date_range"):
            start, end = normalized["date_range"]
            normalized["date_range"] = (start or None, end or None)
        return normalized

    def _build_retrieval_text(self, query_text: str, history: List[Dict[str, object]]) -> str:
        turns = int(self.config["history"]["retrieval_turns"])
        recent = history[-turns:] if turns > 0 else []
        parts = [query_text]
        for item in recent:
            parts.append(f"User: {item['user_query']}")
            parts.append(f"Assistant: {item['answer']}")
        return "\n".join(parts)

    def _compute_weights(self, query_text: str) -> Dict[str, float]:
        base = dict(self.config["retrieval"]["weights"])
        tokens = self._tokenize(query_text)
        if len(tokens) <= 4:
            return {"semantic": 0.3, "bm25": 0.6, "graph": 0.1}
        if len(tokens) >= 20:
            return {"semantic": 0.7, "bm25": 0.15, "graph": 0.15}
        return {"semantic": float(base.get("semantic", 0.6)), "bm25": float(base.get("bm25", 0.25)), "graph": float(base.get("graph", 0.15))}

    def _cache_key(self, text: str, filters: Dict[str, object], weights: Dict[str, float]) -> str:
        payload = {"text": text, "filters": filters, "weights": weights}
        return json.dumps(payload, sort_keys=True)

    def _cache_get(self, key: str) -> Optional[Dict[str, object]]:
        entry = self._cache.get(key)
        if entry:
            entry["last_used"] = time.time()
        return entry

    def _cache_set(self, key: str, entry: Dict[str, object]) -> None:
        entry["last_used"] = time.time()
        self._cache[key] = entry
        max_entries = int(self.config["cache"]["max_entries"])
        if len(self._cache) > max_entries:
            oldest = sorted(self._cache.items(), key=lambda x: x[1]["last_used"])[0][0]
            self._cache.pop(oldest, None)

    def _combine_results(self, results: List[List[Chunk]], weights: Dict[str, float]) -> List[Chunk]:
        combined: Dict[Tuple[str, int], Chunk] = {}
        score_map: Dict[Tuple[str, int], Dict[str, float]] = {}

        for group in results:
            for chunk in group:
                key = (chunk.chunk_type, chunk.chunk_id)
                if key not in combined:
                    combined[key] = chunk
                    score_map[key] = {"semantic": 0.0, "bm25": 0.0, "graph": 0.0}
                score_map[key]["semantic"] = max(score_map[key]["semantic"], float(chunk.meta.get("score_semantic", 0.0)))
                score_map[key]["bm25"] = max(score_map[key]["bm25"], float(chunk.meta.get("score_bm25", 0.0)))
                score_map[key]["graph"] = max(score_map[key]["graph"], float(chunk.meta.get("score_graph", 0.0)))

        max_sem = max((v["semantic"] for v in score_map.values()), default=0.0) or 1.0
        max_bm = max((v["bm25"] for v in score_map.values()), default=0.0) or 1.0
        max_graph = max((v["graph"] for v in score_map.values()), default=0.0) or 1.0

        for key, chunk in combined.items():
            scores = score_map[key]
            norm_sem = max(scores["semantic"], 0.0) / max_sem
            norm_bm = max(scores["bm25"], 0.0) / max_bm
            norm_graph = max(scores["graph"], 0.0) / max_graph
            combined_score = (
                weights["semantic"] * norm_sem
                + weights["bm25"] * norm_bm
                + weights["graph"] * norm_graph
            )
            chunk.score = float(combined_score)
        return list(combined.values())

    def _diversity_rerank(self, chunks: List[Chunk]) -> List[Chunk]:
        max_per_file = int(self.config["retrieval"]["max_per_file"])
        max_per_paragraph = int(self.config["retrieval"]["max_per_paragraph"])
        max_per_page = int(self.config["retrieval"]["max_per_page"])

        per_file: Dict[int, int] = {}
        per_para: Dict[int, int] = {}
        per_page: Dict[int, int] = {}
        diversified: List[Chunk] = []

        for chunk in sorted(chunks, key=lambda c: c.score, reverse=True):
            file_id = int(chunk.meta.get("file_id", -1))
            paragraph_id = int(chunk.meta.get("paragraph_id", chunk.chunk_id))
            page_num = int(chunk.meta.get("page_num", -1))

            if file_id != -1 and per_file.get(file_id, 0) >= max_per_file:
                continue
            if paragraph_id != -1 and per_para.get(paragraph_id, 0) >= max_per_paragraph:
                continue
            if page_num != -1 and per_page.get(page_num, 0) >= max_per_page:
                continue

            diversified.append(chunk)
            if file_id != -1:
                per_file[file_id] = per_file.get(file_id, 0) + 1
            if paragraph_id != -1:
                per_para[paragraph_id] = per_para.get(paragraph_id, 0) + 1
            if page_num != -1:
                per_page[page_num] = per_page.get(page_num, 0) + 1

        return diversified

    async def _generate_answer(
        self,
        query_text: str,
        chunks: List[Chunk],
        history: List[Dict[str, object]],
    ) -> Tuple[str, List[str]]:
        if not chunks:
            return self._no_results_message(query_text), []

        strict_mode = bool(self.config["retrieval"]["strict_mode"])
        answer_style = str(self.config["retrieval"]["answer_style"])

        history_text = self._format_history(history)
        context_text = self._build_context(chunks)

        if len(chunks) > int(self.config["retrieval"]["map_reduce_threshold"]):
            context_text = await self._map_reduce_context(chunks, history_text)

        drafts: List[str] = []
        fallback = self.models.get("synthesizer_fallback")
        draft1 = await self._synthesize(
            query_text,
            context_text,
            history_text,
            answer_style,
            strict_mode,
            fallback_model=fallback,
        )
        drafts.append(draft1)

        for _ in range(4):
            review = await self._self_review(
                history_text,
                context_text,
                drafts[-1],
                answer_style,
                strict_mode,
                fallback_model=fallback,
            )
            drafts.append(review)

        final_answer = await self._finalize_answer(
            history_text,
            context_text,
            drafts,
            answer_style,
            strict_mode,
            fallback_model=fallback,
        )
        return final_answer, drafts

    def _format_citation(self, chunk: Chunk) -> str:
        file_id = chunk.meta.get("file_id", "?")
        page = chunk.meta.get("page_num", "?")
        score = f"{chunk.score:.2f}"
        # Try to link to rendered page if available
        try:
            file_id_int = int(file_id)
            page_int = int(page)
            page_path = self.data_dir / "pages" / f"file_{file_id_int}" / f"page_{page_int:03d}.png"
            if page_path.exists():
                return f"[{file_id}:{page}:{score}](file://{page_path.resolve()})"
        except Exception:
            pass
        return f"[{file_id}:{page}:{score}](#file-{file_id}-page-{page})"

    def _format_history(self, history: List[Dict[str, object]]) -> str:
        lines = []
        for item in history:
            lines.append(f"User: {item['user_query']}")
            lines.append(f"Assistant: {item['answer']}")
        return "\n".join(lines)

    def _build_context(self, chunks: List[Chunk]) -> str:
        lines = []
        for chunk in chunks:
            citation = self._format_citation(chunk)
            lines.append(f"{citation} {chunk.text}")
        return "\n\n".join(lines)

    async def _map_reduce_context(self, chunks: List[Chunk], history_text: str) -> str:
        grouped: Dict[int, List[Chunk]] = {}
        for chunk in chunks:
            file_id = int(chunk.meta.get("file_id", -1))
            grouped.setdefault(file_id, []).append(chunk)

        summaries: List[str] = []
        for file_id, group in grouped.items():
            context = self._build_context(group)
            prompt = (
                "Summarize the key facts for this file only. Use citations. "
                "Only use the provided chunks.\n\n"
                f"History:\n{history_text}\n\n"
                f"Chunks:\n{context}\n\nSummary:"
            )
            summary = await self._call_generate(
                self.models["synthesizer"],
                prompt,
                temperature=0.2,
                fallback_model=self.models.get("synthesizer_fallback"),
            )
            summaries.append(f"[File {file_id} Summary]\n{summary}")
        return "\n\n".join(summaries)

    async def _self_review(
        self,
        history_text: str,
        context_text: str,
        previous_draft: str,
        answer_style: str,
        strict_mode: bool,
        fallback_model: Optional[str] = None,
    ) -> str:
        rules = "Only use provided chunks. If missing, say 'Not in your files.'" if strict_mode else "Prefer the provided chunks."
        prompt = (
            "You are reviewing your own previous answer. Read conversation history carefully 5 times.\n"
            "Check:\n"
            "1. Does it only use provided chunks and cite sources?\n"
            "2. Does it answer the latest question directly?\n"
            "3. Is the logic consistent across conversation?\n"
            "4. Are there contradictions or hallucinations?\n"
            "5. Can it be clearer or more concise?\n\n"
            f"Rules: {rules}\n"
            f"Answer style: {answer_style}\n\n"
            f"History:\n{history_text}\n\n"
            f"Chunks:\n{context_text}\n\n"
            f"Previous draft:\n{previous_draft}\n\n"
            "Rewrite a better version:"
        )
        return await self._call_generate(
            self.models["synthesizer"],
            prompt,
            temperature=0.2,
            fallback_model=fallback_model,
        )

    async def _finalize_answer(
        self,
        history_text: str,
        context_text: str,
        drafts: List[str],
        answer_style: str,
        strict_mode: bool,
        fallback_model: Optional[str] = None,
    ) -> str:
        rules = "Only use provided chunks. If missing, say 'Not in your files.'" if strict_mode else "Prefer the provided chunks."
        top_drafts = "\n\n".join([f"Draft {i+1}:\n{d}" for i, d in enumerate(drafts[-3:])])
        prompt = (
            "Pick the best answer from the drafts or synthesize a better final answer.\n"
            f"Rules: {rules}\n"
            f"Answer style: {answer_style}\n\n"
            f"History:\n{history_text}\n\n"
            f"Chunks:\n{context_text}\n\n"
            f"{top_drafts}\n\nFinal answer:"
        )
        return await self._call_generate(
            self.models["synthesizer"],
            prompt,
            temperature=0.2,
            fallback_model=fallback_model,
        )

    def _update_metrics(self, latency_ms: float) -> None:
        self.metrics["queries"] += 1
        self.metrics["last_latency_ms"] = float(latency_ms)
        total = self.metrics["avg_latency_ms"] * (self.metrics["queries"] - 1) + float(latency_ms)
        self.metrics["avg_latency_ms"] = total / max(1.0, self.metrics["queries"])

    def _no_results_message(self, query_text: str) -> str:
        tokens = self._tokenize(query_text)
        suggestions = ", ".join(tokens[:5]) if tokens else "a more specific query"
        return f"Nothing relevant found. Try a narrower query or include keywords like: {suggestions}."

    def _ensure_sent_index(self, dim: int) -> None:
        if self.sent_index is None:
            self.sent_index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        elif self.sent_index.d != dim:
            raise ValueError("Sentence index dimension mismatch.")

    def _ensure_para_index(self, dim: int) -> None:
        if self.para_index is None:
            self.para_index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        elif self.para_index.d != dim:
            raise ValueError("Paragraph index dimension mismatch.")

    def _add_sentence_vector(self, sent_id: int, vec: np.ndarray) -> None:
        if self._sent_ids is None:
            self._sent_ids = np.array([sent_id], dtype=np.int64)
            self._sent_vectors = vec.reshape(1, -1)
        else:
            self._sent_ids = np.append(self._sent_ids, np.array([sent_id], dtype=np.int64))
            self._sent_vectors = np.vstack([self._sent_vectors, vec.reshape(1, -1)])
        self._sent_vectors_by_id[int(sent_id)] = vec

    def _add_paragraph_vector(self, para_id: int, vec: np.ndarray) -> None:
        if self._para_ids_vec is None:
            self._para_ids_vec = np.array([para_id], dtype=np.int64)
            self._para_vectors = vec.reshape(1, -1)
        else:
            self._para_ids_vec = np.append(self._para_ids_vec, np.array([para_id], dtype=np.int64))
            self._para_vectors = np.vstack([self._para_vectors, vec.reshape(1, -1)])

    def _save_indices(self) -> None:
        if self.sent_index is not None:
            faiss.write_index(self.sent_index, str(self.data_dir / "sent_index.faiss"))
        if self.para_index is not None:
            faiss.write_index(self.para_index, str(self.data_dir / "para_index.faiss"))

    def _save_vectors(self) -> None:
        if self._sent_ids is not None and self._sent_vectors is not None:
            np.save(self.data_dir / "sent_ids.npy", self._sent_ids)
            np.save(self.data_dir / "sent_vectors.npy", self._sent_vectors)
        if self._para_ids_vec is not None and self._para_vectors is not None:
            np.save(self.data_dir / "para_ids.npy", self._para_ids_vec)
            np.save(self.data_dir / "para_vectors.npy", self._para_vectors)

    def _remove_vectors(self, ids: List[int], is_sentence: bool) -> None:
        if not ids:
            return
        ids_set = set(int(i) for i in ids)
        if is_sentence:
            if self._sent_ids is None or self._sent_vectors is None:
                return
            mask = np.array([int(i) not in ids_set for i in self._sent_ids], dtype=bool)
            self._sent_ids = self._sent_ids[mask]
            self._sent_vectors = self._sent_vectors[mask]
            for sid in ids_set:
                self._sent_vectors_by_id.pop(sid, None)
        else:
            if self._para_ids_vec is None or self._para_vectors is None:
                return
            mask = np.array([int(i) not in ids_set for i in self._para_ids_vec], dtype=bool)
            self._para_ids_vec = self._para_ids_vec[mask]
            self._para_vectors = self._para_vectors[mask]

    def _append_query_embedding(self, vec: np.ndarray) -> int:
        if self.query_embeddings is None:
            self.query_embeddings = vec.reshape(1, -1)
            idx = 0
        else:
            idx = self.query_embeddings.shape[0]
            self.query_embeddings = np.vstack([self.query_embeddings, vec.reshape(1, -1)])
        np.save(self.data_dir / "query_embeddings.npy", self.query_embeddings)
        return idx

    def _insert_query_log(
        self,
        query_text: str,
        emb_idx: int,
        chunks: List[str],
        feedback: Optional[float],
        latency_ms: float,
    ) -> int:
        if self.conn is None:
            return -1
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        cur = self.conn.execute(
            "INSERT INTO query_log (query_text, query_embedding_idx, retrieved_chunks, user_feedback, timestamp, latency_ms) VALUES (?, ?, ?, ?, ?, ?)",
            (query_text, emb_idx, json.dumps(chunks), feedback, ts, float(latency_ms)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def _get_weight(self, cluster_id: int, chunk_id: int) -> float:
        key = f"{cluster_id}:{chunk_id}"
        weights = self._get_session_weights()
        return float(weights.get(key, 1.0))

    def _apply_feedback(self, cluster_id: int, chunk_ids: List[int], score: float) -> None:
        if score == 0:
            return
        boost = float(self.config["learning"]["positive_boost"])
        penalty = float(self.config["learning"]["negative_penalty"])
        max_weight = float(self.config["learning"]["max_weight"])
        min_weight = float(self.config["learning"]["min_weight"])

        factor = boost ** abs(score) if score > 0 else penalty ** abs(score)
        weights = self._get_session_weights()
        for chunk_id in chunk_ids:
            key = f"{cluster_id}:{chunk_id}"
            weight = float(weights.get(key, 1.0))
            weight *= factor
            weight = max(min_weight, min(max_weight, weight))
            weights[key] = weight

            if score < 0:
                self._downweight_neighbors(cluster_id, chunk_id, factor, min_weight, max_weight, weights)

    def _cluster_query(self, emb: np.ndarray) -> int:
        clusters = int(self.config["learning"]["query_clusters"])
        if self._hash_matrix is None:
            bits = int(math.ceil(math.log2(clusters)))
            rng = np.random.default_rng(42)
            self._hash_matrix = rng.standard_normal((bits, emb.shape[0])).astype(np.float32)
            self._hash_bits = bits
        signs = (self._hash_matrix @ emb) > 0
        idx = 0
        for i, bit in enumerate(signs):
            if bit:
                idx |= (1 << i)
        return int(idx % clusters)

    def _update_concept_graph(self, chunk_ids: List[int]) -> None:
        if len(chunk_ids) < 2:
            return
        for i in range(len(chunk_ids)):
            for j in range(i + 1, len(chunk_ids)):
                a = int(chunk_ids[i])
                b = int(chunk_ids[j])
                if self.concept_graph.has_edge(a, b):
                    self.concept_graph[a][b]["weight"] += 1.0
                else:
                    self.concept_graph.add_edge(a, b, weight=1.0)

    def _name_topic(self, chunk_ids: List[int], idx: int) -> str:
        words: Dict[str, int] = {}
        for chunk_id in chunk_ids:
            text = self._get_sentence_text(chunk_id)
            for token in self._tokenize(text):
                if token in STOPWORDS:
                    continue
                words[token] = words.get(token, 0) + 1
        top = sorted(words.items(), key=lambda x: x[1], reverse=True)[:3]
        if not top:
            return f"Topic {idx}"
        return " ".join([w for w, _ in top]).title()

    def _community_activation(self, chunk_ids: List[int]) -> float:
        total = 0.0
        for i in range(len(chunk_ids)):
            for j in range(i + 1, len(chunk_ids)):
                a = int(chunk_ids[i])
                b = int(chunk_ids[j])
                if self.concept_graph.has_edge(a, b):
                    total += float(self.concept_graph[a][b].get("weight", 0.0))
        return total

    def _average_embedding(self, chunk_ids: List[int]) -> Optional[np.ndarray]:
        vectors = []
        for chunk_id in chunk_ids:
            vec = self._sent_vectors_by_id.get(int(chunk_id))
            if vec is not None:
                vectors.append(vec)
        if not vectors:
            return None
        avg = np.mean(np.stack(vectors, axis=0), axis=0)
        return self._normalize(avg)

    def _get_sentence_text(self, sentence_id: int) -> str:
        if self.conn is None:
            return ""
        row = self.conn.execute("SELECT text FROM sentences WHERE id = ?", (sentence_id,)).fetchone()
        return row["text"] if row else ""

    def _get_paragraph_text(self, paragraph_id: int) -> str:
        if self.conn is None:
            return ""
        row = self.conn.execute("SELECT text FROM paragraphs WHERE id = ?", (paragraph_id,)).fetchone()
        return row["text"] if row else ""

    def _get_sentence_meta(self, sentence_id: int) -> Dict[str, object]:
        if self.conn is None:
            return {}
        row = self.conn.execute(
            "SELECT file_id, page_num, paragraph_id FROM sentences WHERE id = ?",
            (sentence_id,),
        ).fetchone()
        if row is None:
            return {}
        return {
            "file_id": int(row["file_id"]),
            "page_num": int(row["page_num"]),
            "paragraph_id": int(row["paragraph_id"]),
        }

    def _get_paragraph_meta(self, paragraph_id: int) -> Dict[str, object]:
        if self.conn is None:
            return {}
        row = self.conn.execute(
            "SELECT file_id, page_num FROM paragraphs WHERE id = ?",
            (paragraph_id,),
        ).fetchone()
        if row is None:
            return {}
        return {
            "file_id": int(row["file_id"]),
            "page_num": int(row["page_num"]),
            "paragraph_id": int(paragraph_id),
        }

    def _get_sentence_file_id(self, sentence_id: int) -> Optional[int]:
        if sentence_id in self._sentence_file_cache:
            return self._sentence_file_cache[sentence_id]
        if self.conn is None:
            return None
        row = self.conn.execute("SELECT file_id FROM sentences WHERE id = ?", (sentence_id,)).fetchone()
        if row:
            self._sentence_file_cache[sentence_id] = int(row["file_id"])
            return int(row["file_id"])
        return None

    def _get_paragraph_file_id(self, paragraph_id: int) -> Optional[int]:
        if paragraph_id in self._paragraph_file_cache:
            return self._paragraph_file_cache[paragraph_id]
        if self.conn is None:
            return None
        row = self.conn.execute("SELECT file_id FROM paragraphs WHERE id = ?", (paragraph_id,)).fetchone()
        if row:
            self._paragraph_file_cache[paragraph_id] = int(row["file_id"])
            return int(row["file_id"])
        return None

    def _chunk_in_files(self, chunk_type: str, chunk_id: int, file_ids: List[int]) -> bool:
        if not file_ids:
            return True
        file_id = None
        if chunk_type == "sentence":
            file_id = self._get_sentence_file_id(chunk_id)
        elif chunk_type == "paragraph":
            file_id = self._get_paragraph_file_id(chunk_id)
        return file_id in file_ids if file_id is not None else False

    def _get_file_meta(self, file_id: int) -> Optional[Dict[str, object]]:
        if file_id in self._file_meta_cache:
            return self._file_meta_cache[file_id]
        if self.conn is None:
            return None
        row = self.conn.execute(
            "SELECT id, filename, uploaded_at, doc_type, tags, quality_score, flag_low_quality, flag_outdated, flag_primary_source "
            "FROM files WHERE id = ?",
            (file_id,),
        ).fetchone()
        if row is None:
            return None
        meta = {
            "id": int(row["id"]),
            "filename": row["filename"],
            "uploaded_at": row["uploaded_at"],
            "doc_type": row["doc_type"] or "",
            "tags": row["tags"] or "",
            "quality_score": float(row["quality_score"] or 0.0),
            "flag_low_quality": int(row["flag_low_quality"] or 0),
            "flag_outdated": int(row["flag_outdated"] or 0),
            "flag_primary_source": int(row["flag_primary_source"] or 0),
        }
        self._file_meta_cache[file_id] = meta
        return meta

    def _file_matches_filters(self, file_id: int, filters: Optional[Dict[str, object]]) -> bool:
        if not filters:
            return True
        meta = self._get_file_meta(file_id)
        if meta is None:
            return False
        if filters.get("file_ids"):
            if file_id not in filters["file_ids"]:
                return False
        if filters.get("doc_types"):
            if meta["doc_type"] not in filters["doc_types"]:
                return False
        if filters.get("tags"):
            tags = {t.strip().lower() for t in meta["tags"].split(",") if t.strip()}
            if not tags.intersection({t.lower() for t in filters["tags"]}):
                return False
        if filters.get("flags"):
            flags = filters["flags"]
            if flags.get("low_quality") is True and meta["flag_low_quality"] != 1:
                return False
            if flags.get("outdated") is True and meta["flag_outdated"] != 1:
                return False
            if flags.get("primary_source") is True and meta["flag_primary_source"] != 1:
                return False
        if filters.get("date_range"):
            start, end = filters["date_range"]
            if meta["uploaded_at"]:
                try:
                    uploaded = meta["uploaded_at"][:10]
                    if start and uploaded < start:
                        return False
                    if end and uploaded > end:
                        return False
                except Exception:
                    pass
        return True

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _split_sentences(self, text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _bundle_short_sentences(self, sentences: List[str], min_words: int = 12) -> List[str]:
        bundled: List[str] = []
        buffer: List[str] = []
        count = 0
        for sentence in sentences:
            words = len(self._tokenize(sentence))
            if words < min_words:
                buffer.append(sentence)
                count += words
                if count >= min_words:
                    bundled.append(" ".join(buffer))
                    buffer = []
                    count = 0
            else:
                if buffer:
                    bundled.append(" ".join(buffer))
                    buffer = []
                    count = 0
                bundled.append(sentence)
        if buffer:
            bundled.append(" ".join(buffer))
        return bundled

    def _extract_page_texts(self, reader) -> List[str]:
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return pages

    def _clean_pages(self, pages: List[str]) -> List[str]:
        repeated = self._detect_repeated_lines(pages)
        cleaned = []
        for text in pages:
            cleaned.append(self._clean_text(text, repeated))
        return cleaned

    def _detect_repeated_lines(self, pages: List[str]) -> set:
        line_counts: Dict[str, int] = {}
        total_pages = max(1, len(pages))
        for text in pages:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            unique_lines = set(lines)
            for line in unique_lines:
                if len(line) < 3:
                    continue
                line_counts[line] = line_counts.get(line, 0) + 1
        threshold = max(2, int(total_pages * 0.6))
        return {line for line, count in line_counts.items() if count >= threshold}

    def _clean_text(self, text: str, repeated_lines: set) -> str:
        lines = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                lines.append("")
                continue
            if stripped in repeated_lines:
                continue
            if re.fullmatch(r"\d+", stripped):
                continue
            if re.match(r"^page\s+\d+", stripped, re.IGNORECASE):
                continue
            lines.append(stripped)
        cleaned = "\n".join(lines)
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def _extract_headings(self, paragraphs: List[str]) -> List[str]:
        headings = []
        for paragraph in paragraphs:
            words = paragraph.split()
            if 1 <= len(words) <= 10 and not paragraph.endswith("."):
                headings.append(paragraph)
        return headings

    def _build_paragraph_windows(self, paragraphs: List[str]) -> List[str]:
        if not paragraphs:
            return []
        windows: List[str] = []
        min_tokens = 200
        max_tokens = 400
        for i in range(len(paragraphs)):
            window_parts = [paragraphs[i]]
            token_count = len(self._tokenize(paragraphs[i]))
            j = i + 1
            while j < len(paragraphs) and len(window_parts) < 3:
                next_tokens = len(self._tokenize(paragraphs[j]))
                if token_count + next_tokens > max_tokens:
                    break
                window_parts.append(paragraphs[j])
                token_count += next_tokens
                j += 1
            if token_count < min_tokens and j < len(paragraphs):
                window_parts.append(paragraphs[j])
            windows.append("\n\n".join(window_parts))
        return windows

    def _render_pages(self, pdf_path: str, file_id: int) -> None:
        try:
            from pdf2image import convert_from_path
        except Exception as exc:
            print(f"pdf2image not available: {exc}")
            return

        try:
            pages = convert_from_path(pdf_path)
        except Exception as exc:
            print(f"Could not render PDF pages: {exc}")
            return

        output_dir = self.data_dir / "pages" / f"file_{file_id}"
        output_dir.mkdir(parents=True, exist_ok=True)
        for idx, img in enumerate(pages, start=1):
            path = output_dir / f"page_{idx:03d}.png"
            img.save(path, "PNG")
            if os.getenv("ANVITHA_VISION", "0") == "1":
                self._vision_analyze_page(path, file_id, idx)

    def _vision_analyze_page(self, image_path: Path, file_id: int, page_num: int) -> None:
        if self.conn is None:
            return
        try:
            image_bytes = image_path.read_bytes()
            try:
                response = ollama.generate(
                    model=self.models["vision"],
                    prompt="Summarize the key visual information on this page for retrieval.",
                    images=[image_bytes],
                    options={"temperature": 0},
                )
            except Exception as exc:
                self._raise_ollama_error(exc, self.models["vision"])
            summary = response.get("response", "").strip()
            if summary:
                self.conn.execute(
                    "INSERT INTO structure_nodes (file_id, node_type, title, page_num, parent_id) VALUES (?, ?, ?, ?, ?)",
                    (file_id, "vision", summary[:500], page_num, None),
                )
                self.conn.commit()
        except Exception as exc:
            print(f"Vision analysis failed for {image_path}: {exc}")

    async def _call_generate(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.2,
        images: Optional[List[bytes]] = None,
        fallback_model: Optional[str] = None,
    ) -> str:
        timeout_cfg = self.config.get("timeouts", {})
        timeout = float(timeout_cfg.get("model_seconds", 120))

        def _call() -> str:
            response = ollama.generate(
                model=model,
                prompt=prompt,
                images=images,
                options={"temperature": temperature},
            )
            return response.get("response", "").strip()

        try:
            return await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout)
        except asyncio.TimeoutError as exc:
            if fallback_model and fallback_model != model:
                return await self._call_generate(
                    fallback_model,
                    prompt,
                    temperature=temperature,
                    images=images,
                    fallback_model=None,
                )
            raise RuntimeError(
                f"Model '{model}' timed out after {int(timeout)}s. "
                "On CPU this can be slow. Try a smaller model or increase timeouts.model_seconds in config.json."
            ) from exc
        except Exception as exc:
            self._raise_ollama_error(exc, model)
        return ""

    async def _call_embeddings(self, text: str) -> Dict[str, object]:
        timeout_cfg = self.config.get("timeouts", {})
        timeout = float(timeout_cfg.get("model_seconds", 120))

        def _call() -> Dict[str, object]:
            return ollama.embeddings(model=self.models["embedder"], prompt=text)

        try:
            return await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise RuntimeError(
                f"Embedding model timed out after {int(timeout)}s. "
                "Try a smaller embedder or increase timeouts.model_seconds in config.json."
            ) from exc
        except Exception as exc:
            self._raise_ollama_error(exc, self.models["embedder"])
        return {}

    def _load_json(self, path: Path, default: object) -> object:
        if path.exists():
            return json.loads(path.read_text())
        return default

    def _get_session_weights(self) -> Dict[str, float]:
        session_id = self.session_id or "global"
        if session_id not in self.pathway_weights:
            self.pathway_weights[session_id] = {}
        return self.pathway_weights[session_id]

    def _downweight_neighbors(
        self,
        cluster_id: int,
        chunk_id: int,
        factor: float,
        min_weight: float,
        max_weight: float,
        weights: Dict[str, float],
    ) -> None:
        if self.concept_graph.number_of_nodes() == 0:
            return
        if chunk_id not in self.concept_graph:
            return
        neighbor_factor = min(1.0, factor) * 0.95
        for neighbor in self.concept_graph[chunk_id]:
            key = f"{cluster_id}:{neighbor}"
            current = float(weights.get(key, 1.0))
            current *= neighbor_factor
            current = max(min_weight, min(max_weight, current))
            weights[key] = current

    def _apply_weight_decay_if_needed(self) -> None:
        decay = float(self.config["learning"].get("weight_decay", 1.0))
        if decay >= 1.0:
            return
        today = time.strftime("%Y-%m-%d")
        if self._last_decay == today:
            return
        for session_id, weights in self.pathway_weights.items():
            for key, value in list(weights.items()):
                weights[key] = float(value) * decay
        self._last_decay = today
        self._save_weights()

    def _raise_ollama_error(self, exc: Exception, model: str) -> None:
        message = str(exc)
        if "model" in message and "not found" in message:
            raise RuntimeError(
                f'Ollama model "{model}" not found. Run: ollama pull {model}'
            ) from exc
        if "ConnectionError" in message or "Failed to establish a new connection" in message:
            raise RuntimeError(
                "Could not connect to Ollama. Make sure the Ollama server is running: ollama serve"
            ) from exc
        raise RuntimeError(f"Ollama error with model {model}: {message}") from exc

    def _save_weights(self) -> None:
        payload = {
            "sessions": self.pathway_weights,
            "last_decay": self._last_decay,
        }
        (self.data_dir / "pathway_weights.json").write_text(json.dumps(payload, indent=2))

    def _save_graph(self) -> None:
        edges = [[int(u), int(v), float(d.get("weight", 1.0))] for u, v, d in self.concept_graph.edges(data=True)]
        (self.data_dir / "concept_graph.json").write_text(json.dumps({"edges": edges}, indent=2))

    def _save_topics(self) -> None:
        (self.data_dir / "emergent_topics.json").write_text(json.dumps({"topics": self.emergent_topics}, indent=2))

    def _save_query_state(self) -> None:
        (self.data_dir / "query_state.json").write_text(json.dumps({"query_count": self.query_count}, indent=2))

    def rebuild_indices(self) -> None:
        if self.conn is None:
            raise RuntimeError("Database not initialized.")
        self.sent_index = None
        self.para_index = None
        self._sent_ids = None
        self._sent_vectors = None
        self._sent_vectors_by_id = {}
        self._para_ids_vec = None
        self._para_vectors = None

        sentences = self.conn.execute("SELECT id, text FROM sentences").fetchall()
        paragraphs = self.conn.execute("SELECT id, text FROM paragraphs").fetchall()

        print(f"Rebuilding sentence index: {len(sentences)}")
        for row in sentences:
            vec = self._embed_sync(row["text"])
            self._ensure_sent_index(vec.shape[0])
            self.sent_index.add_with_ids(vec.reshape(1, -1), np.array([int(row["id"])], dtype=np.int64))
            self._add_sentence_vector(int(row["id"]), vec)

        print(f"Rebuilding paragraph index: {len(paragraphs)}")
        for row in paragraphs:
            vec = self._embed_sync(row["text"])
            self._ensure_para_index(vec.shape[0])
            self.para_index.add_with_ids(vec.reshape(1, -1), np.array([int(row["id"])], dtype=np.int64))
            self._add_paragraph_vector(int(row["id"]), vec)

        self.conn.executemany(
            "UPDATE sentences SET embedding_idx = ? WHERE id = ?",
            [(int(row["id"]), int(row["id"])) for row in sentences],
        )
        self.conn.executemany(
            "UPDATE paragraphs SET embedding_idx = ? WHERE id = ?",
            [(int(row["id"]), int(row["id"])) for row in paragraphs],
        )
        self.conn.commit()

        self._save_indices()
        self._save_vectors()
        self._load_bm25()



# ANVITHA RAG

ANVITHA RAG is a fully local, adaptive RAG system that learns from your usage patterns, processes queries in parallel, maintains conversation history, and refines answers with a 5x self-review loop. It runs entirely on your machine with Ollama.

Unlike traditional RAG systems that use static retrieval, ANVITHA RAG implements brain-like principles:
- Adaptive Learning: Pathways strengthen with successful use (Hebbian learning)
- Parallel Processing: Multiple retrieval strategies run at the same time
- Emergent Behavior: Topic clusters are discovered from actual usage
- Conversation Memory: Last turns influence retrieval and answers
- Self-Review: 5-pass critique and rewrite for higher quality
- Clickable citations: links to rendered pages when available
- Auto hardware sense: detects GPU presence and uses a larger synthesizer if available, otherwise stays on CPU-friendly defaults
- Multiple answer styles: concise, step-by-step, bullet-summary, full-explanation, detailed, easy-to-follow

Built for 24GB system RAM. No GPU required.

---

## Table of Contents
- [How It Works](#how-it-works)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Model Setup](#model-setup)
- [Quick Start](#quick-start)
- [Architecture Deep Dive](#architecture-deep-dive)
- [Usage Examples](#usage-examples)
- [Adaptive Learning Explained](#adaptive-learning-explained)
- [Data Directory Structure](#data-directory-structure)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Performance Benchmarks](#performance-benchmarks)

---

## How It Works

### The Core Mechanisms

1. Adaptive Pathways (Learning)
Every time you query, ANVITHA RAG tracks which chunks were helpful. Successful pathways get strengthened (up to 2x boost), unsuccessful ones get weakened (down to 0.3x). Learning is stored per session and decayed over time.

2. Parallel Retrieval
Instead of sequential retrieval -> generation:
- Router decides which retrieval strategies to run
- Semantic, structure (BM25), and graph retrieval run in parallel
- Results are combined with configurable weights

3. Emergent Topic Discovery
ANVITHA RAG builds a graph of co-activated chunks. Periodically, it discovers communities and reuses those clusters for related queries.

4. Conversation Memory
The last 20 turns are saved. The last 3 turns are added to the retrieval query, so follow-ups are context-aware.

5. 5x Self-Review
After the first answer, the synthesizer critiques and rewrites the answer four more times, then produces a final response.

---

## System Requirements

### Minimum Hardware (CPU-Only)
- CPU: Modern 6-8 core CPU (Intel i7 / Ryzen 7 or better recommended)
- RAM: 24GB system RAM (minimum 16GB, 24GB recommended)
- Storage: 20GB free for models + your documents
- OS: Windows 10/11, Linux, or macOS

### Software
- Python 3.10 or 3.11
- Ollama 0.1.20+

### Notes
- GPU is optional. ANVITHA RAG runs on CPU-only systems.
- On CPU, large models will be slower. If needed, use smaller Ollama models.

---

## Installation

### 1. Clone Repository
```powershell
git clone https://github.com/yourusername/anvitha-rag.git
cd anvitha-rag
```

### 2. Create Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

### 3. Install Dependencies
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

**requirements.txt:**
```
ollama>=0.1.20
faiss-cpu>=1.7.4  # faiss-gpu is not available on Windows
numpy>=1.24.0
networkx>=3.1
PyPDF2>=3.0.0
pdf2image>=1.16.3
pillow>=10.0.0
python-magic-bin>=0.4.14  # Windows only
gradio>=4.0.0
sentence-transformers>=2.2.2
rank-bm25>=0.2.2
sqlite-utils>=3.35
python-dotenv>=1.0.0
aiofiles>=23.0.0
pywebview>=4.0.0
```

### 4. Install Poppler (for PDF rendering)
Windows:
```powershell
# Download from: https://github.com/oschwartz10612/poppler-windows/releases/
# Extract to C:\poppler
# Add C:\poppler\Library\bin to PATH
```

Linux:
```bash
sudo apt-get install poppler-utils
```

macOS:
```bash
brew install poppler
```

---

## Model Setup

### Recommended Models (CPU-Only)
```powershell
ollama pull qwen2.5:7b
ollama pull phi3:3.8b
ollama pull nomic-embed-text
```

### Optional Models
```powershell
ollama pull llava:7b   # Vision summaries for PDFs (optional)
# ollama pull qwen2.5:14b  # Large synthesizer (optional, slower on CPU)
```

### Model Roles
- Router: fast decision model for routing.
- Synthesizer: final answer generation and self-review.
- Embedder: vector embeddings.
- Vision: PDF page visual summary (optional, disabled by default).
- Auto-pick: if a GPU is detected (torch optional) and `qwen2.5:14b` is already pulled, ANVITHA RAG will use it as the synthesizer; otherwise it keeps CPU defaults.

CPU-only note: these models run on CPU but will be slower than GPU. The default config uses `qwen2.5:7b` for synthesis and falls back to `phi3:3.8b` if a timeout happens. Vision is off by default for CPU-only systems. To enable it, set `ANVITHA_VISION=1` in your environment.

---

## Quick Start (One File Only)

1. Start Ollama Server
```powershell
ollama serve
```

2. Run ANVITHA RAG (single command)
```powershell
python anvitha.py
```

The app auto-creates the database on first run. You do not need to run separate setup or ingest scripts unless you want CLI automation.

### Simple "Non-Technical" Usage
1. Open the app at `http://127.0.0.1:7860` (it prints the URL in the terminal).
2. Go to the `Files` tab:
   - Click `PDF files` and select one or more PDFs.
   - Click `Ingest` and wait until status says done.
3. Go to the `Chat` tab:
   - (Optional) pick which files to use in `Use these files`. If you select nothing, ANVITHA RAG uses all files.
   - Tip: click `Use all files` to quickly clear the selection.
   - Type your question and click `Send`.

While the model runs, you'll see a `Thinking...` indicator under the chat. When the answer appears:
- Click `Helpful` or `Unhelpful` to teach the system what was correct (adaptive learning).
- Citations like `[2:5:0.82]` are clickable when page images exist (requires Poppler). If Poppler isn't installed, you can still use the `Sources` table in the right panel.
- Answer style menu includes: `concise`, `step-by-step`, `bullet-summary`, `full-explanation`, `detailed`, `easy-to-follow`.

Optional desktop window (does not open a browser):
```powershell
python anvitha.py --desktop
```

---

## Architecture Deep Dive

For a very detailed end-to-end explanation, see `how it works.txt`.

### Architecture Layers
- Ingestion layer: PDF parsing, cleanup, chunking, embeddings.
- Storage layer: SQLite, FAISS, vector caches, learning state.
- Retrieval layer: semantic, BM25, and graph retrieval in parallel.
- Reasoning layer: hybrid scoring, self-review, and synthesis.
- UI layer: Chat and Files for daily use, Advanced for optional controls.

### Core Modules
- `anvitha_rag.py`: Core engine (ingestion, retrieval, learning, self-review).
- `anvitha.py`: Main UI (chat, files, sessions, topics, models). This is the only file you need to run.
- UI niceties: built-in spinner while models run, slightly larger font, dropdown for doc type, clickable citations in answers (links to rendered pages when available).
- `anvitha_app.py`: Desktop wrapper (pywebview) - optional. You can also use `python anvitha.py --desktop`.
- `anvitha_ingest.py`: CLI ingestion (optional for advanced use).
- `anvitha_setup_db.py`: DB bootstrap (optional; auto-run by the app).
- `anvitha_rebuild_indices.py`: Rebuild FAISS indices (optional).

### Component Overview
```
User Query
  -> Router (phi3:3.8b)
  -> Parallel Retrieval:
     - Semantic search (FAISS)
     - Structure search (BM25)
     - Graph search (NetworkX)
  -> Hybrid weighting and diversity re-rank
  -> 5x Self-Review synthesis (qwen2.5:7b, fallback to phi3:3.8b on timeout)
  -> Answer + citations
  -> Feedback updates pathway weights and graph
```

### Architecture Diagram
```
                 +---------------------------+
                 |        ANVITHA UI         |
                 |  Chat, Files, Sessions    |
                 +------------+--------------+
                              |
                              v
                     +--------+--------+
                     |   Query Handler |
                     +--------+--------+
                              |
                              v
                     +--------+--------+
                     |  Router Model   |
                     +---+---------+---+
                         |         |
        +----------------+         +----------------+
        v                                         v
 +------+-------+                          +------+-------+
 | Semantic     |                          | Structure    |
 | FAISS        |                          | BM25         |
 +------+-------+                          +------+-------+
        |                                         |
        +-----------------+-----------------------+
                          v
                 +--------+--------+
                 | Hybrid Scoring  |
                 | + Diversity     |
                 +--------+--------+
                          |
                          v
                 +--------+--------+
                 | Self-Review x5  |
                 | Synthesizer     |
                 +--------+--------+
                          |
                          v
                 +--------+--------+
                 | Final Answer    |
                 | + Citations     |
                 +--------+--------+
                          |
                          v
                 +--------+--------+
                 | Learning + Graph|
                 +-----------------+

Data Stores:
  SQLite (anvitha.db) | FAISS (.faiss) | Vectors (.npy) | JSON state
```

### Detailed Data Flow (Query)
```
User Query
  -> Retrieval context (last 3 turns + query)
  -> Embedding (nomic-embed-text)
  -> Router (phi3:3.8b) selects strategies
  -> Parallel retrieval (FAISS, BM25, Graph)
  -> Weighted merge + diversity re-rank
  -> Map-reduce if context is large
  -> Draft 1 (synthesizer)
  -> Draft 2-5 (self-review loop)
  -> Final answer + citations
  -> Conversation log + metrics
```

### Detailed Data Flow (Ingestion)
```
PDF
  -> Text extraction (PyPDF2)
  -> Cleaning (headers, footers, page numbers)
  -> Paragraph windows (2-3 paragraphs, 200-400 tokens)
  -> Sentence bundling (short sentences merged)
  -> SQLite storage (files, paragraphs, sentences, structure_nodes)
  -> Embeddings (nomic-embed-text)
  -> FAISS indices (.faiss + .npy)
  -> Optional vision summaries (llava)
```

### Data Stores
- SQLite: `data/anvitha.db`
- FAISS indices: `data/sent_index.faiss`, `data/para_index.faiss`
- Vector caches: `data/sent_vectors.npy`, `data/para_vectors.npy`
- Learning state: `data/pathway_weights.json`, `data/concept_graph.json`, `data/emergent_topics.json`

### Performance and Reliability
- Parallel retrieval keeps latency close to the slowest strategy, not the sum.
- Cache stores recent retrievals (default last 50).
- Model calls use timeouts; missing model errors are explicit.
- Graph updates and topic discovery are kept out of the critical path.

---

## Usage Examples

### Basic Query
```python
import asyncio
from anvitha_rag import BrainRAG

async def main():
    rag = BrainRAG()
    await rag.initialize()
    answer = await rag.query("What is quantum entanglement?")
    print(answer)

asyncio.run(main())
```

### Query With Filters
```python
answer = await rag.query(
    "Summarize the key findings",
    filters={
        "file_ids": [1, 2],
        "doc_types": ["report"],
        "tags": ["climate"],
    }
)
```

---

## Adaptive Learning Explained

- Pathway weights are stored per session.
- Positive feedback increases weights (boost).
- Negative feedback decreases weights and nearby graph nodes.
- Weights decay weekly to avoid stale preferences.

---

## Data Directory Structure

```
anvitha-rag/
|-- data/
|   |-- anvitha.db             # Main SQLite database
|   |-- pathway_weights.json   # Adaptive learning state
|   |-- concept_graph.json     # Emergent topic graph
|   |-- emergent_topics.json   # Discovered topics
|   |-- sent_index.faiss       # Sentence-level FAISS index
|   |-- para_index.faiss       # Paragraph-level FAISS index
|   |-- sent_ids.npy           # Sentence IDs
|   |-- sent_vectors.npy       # Sentence embeddings
|   |-- para_ids.npy           # Paragraph IDs
|   |-- para_vectors.npy       # Paragraph embeddings
|   `-- pages/                 # Rendered PDF pages
|-- anvitha.py                 # Main application
|-- anvitha_app.py             # Desktop app wrapper
|-- anvitha_rag.py             # Core BrainRAG class
|-- anvitha_ingest.py          # PDF ingestion script
|-- anvitha_setup_db.py        # Database initialization
|-- anvitha_rebuild_indices.py # Rebuild FAISS indices
|-- how it works.txt           # Detailed system flow documentation
|-- requirements.txt
`-- README.md
```

---

## Configuration

### config.json (already included)
```json
{
  "models": {
    "router": "phi3:3.8b",
    "workers": "qwen2.5:7b",
    "synthesizer": "qwen2.5:7b",
    "synthesizer_fallback": "phi3:3.8b",
    "embedder": "nomic-embed-text",
    "vision": "llava:7b"
  },
  "parallel": {"max_workers": 1, "worker_timeout": 30},
  "retrieval": {
    "top_k_semantic": 10,
    "top_k_structure": 5,
    "top_k_graph": 5,
    "weights": {"semantic": 0.6, "bm25": 0.25, "graph": 0.15},
    "max_per_file": 2,
    "max_per_paragraph": 2,
    "max_per_page": 3,
    "enable_graph": false,
    "strict_mode": true,
    "answer_style": "concise",
    "map_reduce_threshold": 12
  },
  "learning": {
    "positive_boost": 1.15,
    "negative_penalty": 0.85,
    "max_weight": 2.0,
    "min_weight": 0.3,
    "query_clusters": 50,
    "weight_decay": 0.99
  },
  "emergent": {
    "min_cluster_size": 5,
    "discovery_frequency": 100,
    "resolution": 1.0,
    "prune_days": 30
  },
  "history": {"max_turns": 20, "retrieval_turns": 3},
  "cache": {"max_entries": 50},
  "timeouts": {"model_seconds": 180},
  "ui": {"port": 7860, "share": false, "theme": "default"}
}
```

---

## Troubleshooting

### Missing Models
```powershell
ollama list
ollama pull nomic-embed-text
```

### Missing Dependencies
```powershell
pip install -r requirements.txt
```

### Model Timeouts (CPU)
If you see `Model ... timed out`:
1. Use smaller models (default is `qwen2.5:7b`).
2. Increase `timeouts.model_seconds` in `config.json` (for example 240 or 300).
3. Reduce `top_k` in the Advanced tab to shrink context.

### PDF Page Rendering Warning
If you see `Could not render PDF pages`, Poppler is not installed or on PATH. The app will still ingest text, but page previews and vision summaries will be skipped.

### Citations Not Clickable / Don't Open
Clickable citations need rendered page images. If they don't open:
1. Install Poppler and re-ingest the PDF(s) so `data/pages/` gets created.
2. Some browsers block `file://` links from a web page. In that case, use the `Sources` panel or open the image directly from `data/pages/file_<id>/page_<num>.png`.

---

## Roadmap

- More advanced reranking
- Better source viewing and file navigation
- More detailed performance dashboards

---

## Performance Benchmarks

CPU-only performance varies by model and hardware. Use smaller models for faster answers. Increase `timeouts.model_seconds` if you see timeouts.

---

## License

MIT License - see `LICENSE` file

---

Built with care by developers who believe RAG should learn, not just retrieve.

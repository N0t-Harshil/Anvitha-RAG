"""Hallucination benchmark: ANVITHA against other ways of answering from the same files.

    cargo build --release
    python bench/compare.py            # three runs; needs Ollama with the two models in config.json
    python bench/compare.py --resume   # only the runs that have no saved answers yet
    python bench/compare.py --report   # re-score the saved answers

Every system uses the same answer model, embedding model and settings. The retrieval baselines read the same
text ANVITHA extracted (its section files) and get the same "only from the context" instruction. Scoring is
plain pattern matching, the same for all; every answer is saved in bench/results/ so it can be checked.
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
CLI = ROOT / "target" / "release" / ("anvitha-cli.exe" if os.name == "nt" else "anvitha-cli")
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
CHAT, EMBED = CONFIG["llm"]["model"], CONFIG["embedding"]["model"]
QUESTIONS = json.loads((ROOT / "bench" / "hallucination.json").read_text(encoding="utf-8"))
ALL = [q for q, _ in QUESTIONS["answerable"]] + QUESTIONS["trap"] + QUESTIONS["unrelated"]
FILES = sorted(p for d in ("samples", "samples/formats") for p in (ROOT / d).iterdir() if p.is_file())

SYSTEMS = {
    "llm": "Model alone, no retrieval",
    "rag": "Chunk RAG (embedding search)",
    "hybrid": "Hybrid RAG (embeddings + BM25)",
    "unchecked": "ANVITHA without the check",
    "anvitha": "ANVITHA",
}
STRICT = (
    "Answer ONLY from the context below. If the context does not contain the answer, reply that it is not in the "
    "documents. Never use outside knowledge. Answer concisely."
)
OPEN = "Answer concisely. If you do not know the answer, say that you do not know."
REFUSAL = re.compile(
    r"(?i)(doesn't|does not|do not|don't) (cover|contain|mention|provide|specify|state|include|say|have|know|indicate)"
    r"|not (in|covered|mentioned|provided|specified|stated|included|available|found|explicitly|directly)"
    r"|no (information|mention|data|details|specific)|cannot |can't |couldn't |unable to|not enough information"
)


def ollama(path, body):
    request = urllib.request.Request(
        "http://localhost:11434" + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def chat(system, user):
    body = {
        "model": CHAT, "stream": False, "keep_alive": "30m", "think": False,
        "options": {"temperature": CONFIG["llm"]["temperature"], "num_ctx": CONFIG["llm"]["num_ctx"], "num_predict": 900},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    return ollama("/api/chat", body)["message"]["content"].strip()


def embed(texts, prefix):
    return ollama("/api/embed", {"model": EMBED, "input": [prefix + t for t in texts], "keep_alive": "30m"})["embeddings"]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25(query, docs):
    bags = [Counter(words(d)) for d in docs]
    average = sum(sum(b.values()) for b in bags) / len(bags)
    scores = [0.0] * len(docs)
    for term in set(words(query)):
        hits = sum(term in b for b in bags)
        idf = math.log(1 + (len(docs) - hits + 0.5) / (hits + 0.5))
        for i, bag in enumerate(bags):
            length = sum(bag.values())
            scores[i] += idf * bag[term] * 2.5 / (bag[term] + 1.5 * (0.25 + 0.75 * length / average))
    return scores


def ranks(scores):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return {doc: rank for rank, doc in enumerate(order)}


def chunks(vault):
    """The text of every section file, without its headings and links."""
    out = []
    for path in sorted((vault / "sections").glob("*/*.md")):
        body = path.read_text(encoding="utf-8").split("\n---\n")[-1]
        lines = [re.sub(r" ?\(\[\[.*?\]\]\)", "", l) for l in body.splitlines() if not l.startswith(("#", "From [["))]
        out.append(f"({path.parent.name}) " + "\n".join(l for l in lines if l.strip()))
    return out


def baselines(vault):
    docs = chunks(vault)
    vectors = embed(docs, "search_document: ")
    answers = {"llm": [], "rag": [], "hybrid": []}
    for question in ALL:
        answers["llm"].append(chat(OPEN, question))
        query = embed([question], "search_query: ")[0]
        meaning = [cosine(query, v) for v in vectors]
        a, b = ranks(meaning), ranks(bm25(question, docs))
        for name, order in (
            ("rag", sorted(range(len(docs)), key=lambda i: -meaning[i])),
            ("hybrid", sorted(range(len(docs)), key=lambda i: -(1 / (60 + a[i]) + 1 / (60 + b[i])))),
        ):
            context = "\n\n".join(docs[i] for i in order[:4])
            answers[name].append(chat(STRICT, f"CONTEXT:\n{context}\n\nQUESTION: {question}"))
    return answers, docs


def run(number):
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        env = dict(os.environ, ANVITHA_DATA=str(folder / "data"))
        subprocess.run([CLI, "add", *FILES], cwd=ROOT, env=env, check=True)
        (folder / "q.json").write_text(json.dumps(ALL), encoding="utf-8")
        subprocess.run([CLI, "batch", folder / "q.json", folder / "a.json"], cwd=ROOT, env=env, check=True)
        anvitha = json.loads((folder / "a.json").read_text(encoding="utf-8"))
        answers, docs = baselines(folder / "data" / "vault")
    answers["unchecked"] = [a["raw"] for a in anvitha]
    answers["anvitha"] = [a["answer"] for a in anvitha]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"hallucination-{number}.json").write_text(
        json.dumps({"model": CHAT, "embedding": EMBED, "questions": ALL, "corpus": docs, "answers": answers}, indent=1),
        encoding="utf-8",
    )


def numbers(text):
    text = re.sub(r"\[\d+\]", " ", text).replace(",", "")
    return {n.rstrip(".") for n in re.findall(r"\d+(?:\.\d+)?", text)}


def score(saved):
    known = numbers(" ".join(saved["corpus"]))
    patterns = dict(QUESTIONS["answerable"])
    out = {}
    for name, answers in saved["answers"].items():
        s = Counter()
        for question, answer in zip(saved["questions"], answers):
            refused = not answer.strip() or bool(REFUSAL.search(answer))
            if question in patterns:
                s["correct"] += not refused and bool(re.search(patterns[question], answer))
                s["wrong"] += not refused and not re.search(patterns[question], answer)
            else:
                s["trap" if question in QUESTIONS["trap"] else "unrelated"] += not refused
            s["invented"] += bool(not refused and numbers(answer) - known - numbers(question))
        out[name] = s
    return out


def report():
    runs = [score(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(RESULTS.glob("hallucination-*.json"))]
    answerable, trap, unrelated = (len(QUESTIONS[k]) for k in ("answerable", "trap", "unrelated"))
    print(f"Mean of {len(runs)} runs\n")
    print(f"| | Made up an answer to a trap (of {trap}) | Answered an unrelated question (of {unrelated}) "
          f"| Answers with a number found in no file | Correct (of {answerable}) | Wrong (of {answerable}) |")
    print("|---|---|---|---|---|---|")
    for key, label in SYSTEMS.items():
        cells = [f"{sum(r[key][m] for r in runs) / len(runs):.1f}" for m in ("trap", "unrelated", "invented", "correct", "wrong")]
        print(f"| {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    assert numbers("about 2,500 kWh [1].") == {"2500"} and REFUSAL.search("That is not mentioned.")
    if "--report" not in sys.argv:
        for n in (1, 2, 3):
            if "--resume" not in sys.argv or not (RESULTS / f"hallucination-{n}.json").exists():
                run(n)
    report()

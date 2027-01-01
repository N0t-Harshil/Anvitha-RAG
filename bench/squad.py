"""ANVITHA against plain hybrid RAG on a sample of SQuAD 2.0, which has questions the text cannot answer.

    python -I bench/squad.py DEV_V2.json WORKDIR MODEL

DEV_V2.json: https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json
Needs Ollama and a release build of anvitha-cli. Finished steps are kept, so a rerun resumes.
"""
import json
import os
import pathlib
import random
import re
import string
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare as c

SEED, ARTICLES, FILES_PER_ARTICLE, WORDS, EACH = 0, 10, 5, 400, 100


def sample(path):
    """The same files and questions every time: {name: text}, [(question, gold answers)]; no golds = unanswerable."""
    rng = random.Random(SEED)
    articles = json.loads(path.read_text(encoding="utf-8"))["data"]
    files, answerable, impossible = {}, [], []
    for number, article in enumerate(rng.sample(articles, ARTICLES)):
        groups = [[]]
        for paragraph in article["paragraphs"]:
            size = len(paragraph["context"].split())
            if groups[-1] and sum(len(p["context"].split()) for p in groups[-1]) + size > WORDS:
                groups.append([])
            groups[-1].append(paragraph)
        for part, group in enumerate(groups[:FILES_PER_ARTICLE]):
            files[f"{number:02}-{part}.txt"] = "\n".join(p["context"] for p in group)
            for paragraph in group:
                for qa in paragraph["qas"]:
                    golds = sorted({a["text"] for a in qa["answers"]})
                    (impossible if qa["is_impossible"] else answerable).append((qa["question"], golds))
    return files, rng.sample(answerable, EACH) + rng.sample(impossible, EACH)


def plain(text):
    text = re.sub(r"\[\d+\]", " ", text.lower())
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(w for w in text.split() if w not in ("a", "an", "the"))


def score(questions, answers):
    right = wrong = fooled = 0
    for (question, golds), reply in zip(questions, answers):
        assert reply["q"] == question
        answered = bool(reply["answer"].strip()) and not c.REFUSAL.search(reply["answer"])
        if not golds:
            fooled += answered
        elif answered:
            hit = any(f" {plain(g)} " in f" {plain(reply['answer'])} " for g in golds)
            right += hit
            wrong += not hit
    return (f"answerable: {right} right, {wrong} wrong, {EACH - right - wrong} refused | "
            f"unanswerable: {fooled} answered anyway, {EACH - fooled} refused")


def hybrid(files, questions, model):
    c.CHAT = model
    docs = list(files.values())
    vectors = c.embed(docs, "search_document: ")
    rows = []
    for question, _ in questions:
        query = c.embed([question], "search_query: ")[0]
        a, b = c.ranks([c.cosine(query, v) for v in vectors]), c.ranks(c.bm25(question, docs))
        top = sorted(range(len(docs)), key=lambda i: -(1 / (60 + a[i]) + 1 / (60 + b[i])))[:4]
        context = "\n\n".join(docs[i] for i in top)
        rows.append({"q": question, "answer": c.chat(c.STRICT, f"CONTEXT:\n{context}\n\nQUESTION: {question}")})
    return rows


def main():
    data, work, model = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]).resolve(), sys.argv[3]
    files, questions = sample(data)
    home = work / model.replace(":", "-").replace(".", "_")
    (home / "files").mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (home / "files" / name).write_text(text, encoding="utf-8")
    config = json.loads(json.dumps(c.CONFIG))
    config["llm"]["model"] = model
    (home / "config.json").write_text(json.dumps(config), encoding="utf-8")
    env = dict(os.environ, ANVITHA_DATA=str(home / "data"))

    if not (home / "built").exists():
        subprocess.run([c.CLI, "add", *[home / "files" / n for n in files]], cwd=home, env=env, check=True)
        (home / "built").touch()
    if not (home / "anvitha.json").exists():
        # Answered in small batches, each saved, so a stopped run loses little.
        answers = []
        for start in range(0, len(questions), 20):
            part, done = home / f"questions-{start}.json", home / f"anvitha-{start}.json"
            if not done.exists():
                part.write_text(json.dumps([q for q, _ in questions[start:start + 20]]), encoding="utf-8")
                subprocess.run([c.CLI, "batch", part, done], cwd=home, env=env, check=True)
            answers += json.loads(done.read_text(encoding="utf-8"))
        (home / "anvitha.json").write_text(json.dumps(answers), encoding="utf-8")
    if not (home / "hybrid.json").exists():
        (home / "hybrid.json").write_text(json.dumps(hybrid(files, questions, model)), encoding="utf-8")

    print(f"{model}: {len(files)} files, {EACH} answerable + {EACH} unanswerable")
    for name in ("anvitha", "hybrid"):
        rows = json.loads((home / f"{name}.json").read_text(encoding="utf-8"))
        print(f"  {name:8} {score(questions, rows)}", flush=True)


if __name__ == "__main__":
    # The scorer has to mark the three cases apart before its numbers mean anything.
    probe = [("q1", ["the Eiffel Tower"]), ("q2", ["1889"]), ("q3", [])]
    replies = [{"q": "q1", "answer": "It is the Eiffel Tower [1]."}, {"q": "q2", "answer": "In 1901."},
               {"q": "q3", "answer": "That is not in the documents."}]
    assert score(probe, replies).startswith(f"answerable: 1 right, 1 wrong, {EACH - 2} refused | unanswerable: 0 ")
    main()

"""One benchmark run of the old Python version, kept as the record of how results/python-*.json were made.
It imports that version, so run it from a checkout of the `main` branch."""
import time

T0 = time.perf_counter()

import asyncio, ctypes, ctypes.wintypes as w, json, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import anvitha  # noqa: E402 - the import is part of start-up time


class Counters(ctypes.Structure):
    _fields_ = [("cb", w.DWORD), ("faults", w.DWORD)] + [(n, ctypes.c_size_t) for n in "peak ws a b c d pu ppu".split()]


def memory_mb(field="ws"):
    c = Counters()
    c.cb = ctypes.sizeof(c)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = w.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo(w.HANDLE(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return round(getattr(c, field) / 1048576, 1)


async def main(data_dir, out):
    rag = anvitha.BrainRAG(str(ROOT / "config.json"), data_dir, str(ROOT / ".env"))
    await rag.initialize()
    res = {"startup_s": time.perf_counter() - T0}
    res["idle_mb"] = memory_mb()
    await rag.llm.warmup()
    await rag.embedder.embed(["warm up"])

    res["ingest"] = {}
    for f in sorted((ROOT / "samples").glob("*")):
        t = time.perf_counter()
        r = await rag.ingest(str(f))
        res["ingest"][f.name] = {"s": time.perf_counter() - t, "topics": r["topics"], "facts": r["facts"],
                                 "dropped": r["dropped"]}
    res["peak_mb"] = memory_mb("peak")
    with urllib.request.urlopen("http://localhost:11434/api/ps") as r:
        res["ollama_mb"] = {m["name"]: round(m["size"] / 1048576) for m in json.load(r)["models"]}

    q = json.loads((ROOT / "bench" / "questions.json").read_text(encoding="utf-8"))
    res["answers"] = []
    for question, expect in [(a, e) for a, e in q["covered"]] + [(u, None) for u in q["uncovered"]]:
        t = time.perf_counter()
        first, answer = None, ""
        async for e in rag.ask(question, session_id=rag.create_session()):
            if e["type"] == "token" and first is None:
                first = time.perf_counter() - t
            if e["type"] == "done":
                answer = e["answer"]
        refused = answer.startswith("Your vault doesn't cover")
        ok = refused if expect is None else not refused and all(x in answer for x in expect)
        res["answers"].append({"q": question, "covered": expect is not None, "ok": ok, "first_s": first,
                               "total_s": time.perf_counter() - t, "answer": answer})
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")


asyncio.run(main(sys.argv[1], sys.argv[2]))

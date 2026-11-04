"""ANVITHA: run this file to start the app.

    python anvitha.py              # opens http://127.0.0.1:7860 in your browser
    python anvitha.py --desktop    # native window (needs pywebview)
    python anvitha.py --no-browser --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import tempfile
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from anvitha_extract import SUPPORTED_EXTENSIONS
from anvitha_llm import LLMError
from anvitha_rag import BrainRAG

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"

DATA_DIR = Path(os.environ.get("ANVITHA_DATA", ROOT / "data"))
rag = BrainRAG(config_path=str(ROOT / "config.json"), data_dir=str(DATA_DIR), env_path=str(ROOT / ".env"))
app = FastAPI(title="ANVITHA", docs_url=None, redoc_url=None)


class CachedStatic(StaticFiles):
    async def get_response(self, path: str, scope):  # type: ignore[override]
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"  # revalidate with ETag: instant reloads, never stale
        return response


app.mount("/static", CachedStatic(directory=str(WEB)), name="static")


@app.on_event("startup")
async def _startup() -> None:
    await rag.initialize()
    if rag.llm is not None:
        asyncio.create_task(rag.llm.warmup())


@app.exception_handler(LLMError)
async def _llm_error(_: Request, exc: LLMError) -> JSONResponse:
    return JSONResponse({"error": str(exc)}, status_code=502)


@app.exception_handler(ValueError)
async def _value_error(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse({"error": str(exc)}, status_code=400)


@app.exception_handler(FileNotFoundError)
async def _not_found(_: Request, exc: FileNotFoundError) -> JSONResponse:
    return JSONResponse({"error": f"Not found: {exc}"}, status_code=404)


def ndjson(events: AsyncIterator[Dict[str, Any]]) -> StreamingResponse:
    async def body() -> AsyncIterator[bytes]:
        try:
            async for event in events:
                yield (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
        except (LLMError, ValueError) as exc:
            yield (json.dumps({"type": "error", "error": str(exc)}) + "\n").encode("utf-8")
        except Exception as exc:  # noqa: BLE001 - always end the stream with a readable error
            yield (json.dumps({"type": "error", "error": f"Unexpected error: {exc}"}) + "\n").encode("utf-8")

    return StreamingResponse(body(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/status")
async def status() -> Dict[str, Any]:
    return {
        "llm": rag.llm.label if rag.llm else None,
        "llm_provider": rag.config["llm"]["provider"],
        "llm_model": rag.config["llm"]["model"],
        "embedding": rag.embedder.label if rag.embedder else None,
        "stats": rag.stats(),
        "session_id": rag._ensure_session(),
    }


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------


@app.post("/api/chat")
async def chat(payload: Dict[str, Any]) -> StreamingResponse:
    question = str(payload.get("question", "")).strip()
    if not question:
        raise HTTPException(400, "Ask a question first.")
    return ndjson(rag.ask(question, session_id=payload.get("session_id"), style=payload.get("style")))


@app.post("/api/feedback")
async def feedback(payload: Dict[str, Any]) -> Dict[str, Any]:
    rag.record_feedback(int(payload["conversation_id"]), float(payload["score"]))
    return {"ok": True}


@app.get("/api/sessions")
async def sessions() -> List[Dict[str, Any]]:
    return rag.list_sessions()


@app.post("/api/sessions")
async def new_session(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    sid = rag.create_session((payload or {}).get("name"))
    return {"session_id": sid}


@app.patch("/api/sessions/{sid}")
async def rename_session(sid: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    rag.rename_session(sid, str(payload.get("name", "")))
    return {"ok": True}


@app.delete("/api/sessions/{sid}")
async def delete_session(sid: str) -> Dict[str, Any]:
    rag.delete_session(sid)
    return {"ok": True}


@app.get("/api/sessions/{sid}/messages")
async def session_messages(sid: str) -> List[Dict[str, Any]]:
    return rag.get_history(sid, limit=200)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


@app.get("/api/files")
async def files() -> List[Dict[str, Any]]:
    return rag.list_files()


@app.post("/api/files")
async def upload(files: List[UploadFile] = File(...)) -> StreamingResponse:
    tmpdir = Path(tempfile.mkdtemp(prefix="anvitha_"))
    saved = []
    for f in files:
        name = Path(f.filename or "document").name
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        dest = tmpdir / name
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append((dest, name))

    async def events() -> AsyncIterator[Dict[str, Any]]:
        if not saved:
            yield {"type": "error", "error": "No supported files. Use PDF, TXT or MD."}
            return
        try:
            for i, (path, name) in enumerate(saved, start=1):
                queue: asyncio.Queue = asyncio.Queue()

                def progress(e: Dict[str, Any], _n=name, _i=i) -> None:
                    queue.put_nowait({"type": "progress", "file": _n, "index": _i, "count": len(saved), **e})

                task = asyncio.create_task(rag.ingest(str(path), display_name=name, progress=progress))
                while not task.done() or not queue.empty():
                    try:
                        yield await asyncio.wait_for(queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                exc = task.exception()
                if exc:
                    yield {"type": "error", "file": name, "error": str(exc)}
            yield {"type": "finished", "stats": rag.stats()}
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    return ndjson(events())


@app.post("/api/files/{file_id}/build")
async def rebuild(file_id: int) -> StreamingResponse:
    async def events() -> AsyncIterator[Dict[str, Any]]:
        queue: asyncio.Queue = asyncio.Queue()
        task = asyncio.create_task(rag.build_vault_for_file(
            file_id, progress=lambda e: queue.put_nowait({"type": "progress", **e})))
        while not task.done() or not queue.empty():
            try:
                yield await asyncio.wait_for(queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
        if task.exception():
            yield {"type": "error", "error": str(task.exception())}
        yield {"type": "finished", "stats": rag.stats()}

    return ndjson(events())


@app.delete("/api/files/{file_id}")
async def delete_file(file_id: int) -> Dict[str, Any]:
    return await rag.delete_file(file_id)


@app.get("/api/originals/{name}")
async def original(name: str) -> FileResponse:
    path = rag.original_path(name)
    return FileResponse(path, headers={"Content-Disposition": f'inline; filename="{path.name}"'})


# ---------------------------------------------------------------------------
# Vault
# ---------------------------------------------------------------------------


@app.get("/api/vault/topics")
async def topics() -> Dict[str, Any]:
    await rag.refresh_vault()
    return {"topics": rag.list_topics(), "sources": rag.list_sources(), "stats": rag.stats()}


@app.get("/api/vault/note")
async def note(path: str) -> Dict[str, Any]:
    return rag.get_note(path)


@app.put("/api/vault/note")
async def save_note(payload: Dict[str, Any]) -> Dict[str, Any]:
    return await rag.save_note(str(payload["path"]), str(payload["content"]))


@app.get("/api/vault/resolve")
async def resolve(target: str) -> Dict[str, Any]:
    return {"path": rag.resolve_link(target)}


@app.get("/api/vault/graph")
async def graph() -> Dict[str, Any]:
    return rag.graph()


@app.get("/api/vault/log")
async def log() -> List[Dict[str, Any]]:
    return rag.log_entries()


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@app.get("/api/settings")
async def get_settings() -> Dict[str, Any]:
    return rag.settings()


@app.put("/api/settings")
async def put_settings(payload: Dict[str, Any]) -> Dict[str, Any]:
    return await rag.update_settings(payload)


@app.post("/api/settings/key")
async def put_key(payload: Dict[str, Any]) -> Dict[str, Any]:
    rag.save_api_key(str(payload["provider"]), str(payload["key"]))
    return rag.settings()


@app.get("/api/providers/{provider}/models")
async def provider_models(provider: str, base_url: str = "") -> Dict[str, Any]:
    try:
        return {"models": await rag.provider_models(provider, base_url)}
    except LLMError as exc:
        return {"models": [], "error": str(exc)}


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return await rag.health()


@app.post("/api/settings/test")
async def test_settings() -> Dict[str, Any]:
    return await rag.test_connection()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def serve(host: str, port: int, open_browser: bool) -> None:
    import uvicorn

    url = f"http://{host}:{port}"
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"ANVITHA running at {url}  (Ctrl+C to stop)")
    uvicorn.run(app, host=host, port=port, log_level="warning")


def main() -> None:
    parser = argparse.ArgumentParser(description="ANVITHA: a local knowledge vault you can chat with.")
    parser.add_argument("--port", type=int, default=int(rag.config["server"]["port"]))
    parser.add_argument("--host", default=rag.config["server"]["host"])
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--desktop", action="store_true", help="open in a native window (pywebview)")
    args = parser.parse_args()

    if args.desktop:
        try:
            import webview
        except ModuleNotFoundError:
            raise SystemExit("pywebview is not installed. Run: pip install pywebview")
        threading.Thread(target=serve, args=(args.host, args.port, False), daemon=True).start()
        time.sleep(1.0)
        webview.create_window("ANVITHA", f"http://{args.host}:{args.port}", width=1280, height=820)
        webview.start()
        return
    serve(args.host, args.port, open_browser=not args.no_browser and rag.config["server"]["open_browser"])


if __name__ == "__main__":
    main()

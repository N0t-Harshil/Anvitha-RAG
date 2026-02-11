import argparse
import asyncio
import sys
import threading
import time
from typing import Dict, List, Tuple, Any

from anvitha_rag import BrainRAG

rag = BrainRAG()
_initialized = False
_lock = asyncio.Lock()
CHATBOT_USES_MESSAGES = False


async def _ensure_init() -> None:
    global _initialized
    if _initialized:
        return
    await rag.initialize()
    _initialized = True


def _format_choice(file_info: dict) -> str:
    return (
        f"{file_info['id']} | {file_info['filename']} "
        f"(pages={file_info['total_pages']}, "
        f"sentences={file_info['total_sentences']}, "
        f"paragraphs={file_info['total_paragraphs']})"
    )


def _parse_file_ids(choices: List[str]) -> List[int]:
    file_ids: List[int] = []
    for choice in choices or []:
        try:
            file_id = int(choice.split("|", 1)[0].strip())
            file_ids.append(file_id)
        except (ValueError, IndexError):
            continue
    return file_ids


def _parse_session(choice: str) -> str:
    if not choice:
        return ""
    return choice.split("|", 1)[0].strip()


async def _get_file_choices() -> List[str]:
    await _ensure_init()
    return [_format_choice(info) for info in rag.list_files()]


async def _get_doc_type_choices() -> List[str]:
    await _ensure_init()
    types = sorted({f.get("doc_type") for f in rag.list_files() if f.get("doc_type")})
    return types


async def _get_session_choices() -> List[str]:
    await _ensure_init()
    sessions = rag.list_sessions()
    return [f"{s['session_id']} | {s['name']}" for s in sessions]


async def _get_topic_choices() -> List[str]:
    await _ensure_init()
    topics = rag.list_topics()
    return [f"{t['id']} | {t['name']} (votes={t['votes']})" for t in topics]


def _build_filters(
    selected_files: List[str],
    doc_types: List[str],
    tags: str,
    date_start: str,
    date_end: str,
    low_quality: bool,
    outdated: bool,
    primary_source: bool,
) -> Dict[str, object]:
    filters: Dict[str, object] = {}
    file_ids = _parse_file_ids(selected_files)
    if file_ids:
        filters["file_ids"] = file_ids
    if doc_types:
        filters["doc_types"] = doc_types
    if tags:
        filters["tags"] = [t.strip() for t in tags.split(",") if t.strip()]
    if date_start or date_end:
        filters["date_range"] = (date_start or None, date_end or None)
    flags = {}
    if low_quality:
        flags["low_quality"] = True
    if outdated:
        flags["outdated"] = True
    if primary_source:
        flags["primary_source"] = True
    if flags:
        filters["flags"] = flags
    return filters


def _append_user_turn(history: List[Any], message: str) -> List[Any]:
    if CHATBOT_USES_MESSAGES:
        return history + [{"role": "user", "content": message}, {"role": "assistant", "content": ""}]
    return history + [(message, "")]


def _update_last_answer(history: List[Any], answer: str) -> None:
    if not history:
        return
    if CHATBOT_USES_MESSAGES:
        history[-1] = {"role": "assistant", "content": answer}
    else:
        user = history[-1][0]
        history[-1] = (user, answer)


def _normalize_history(history: List[Any]) -> List[Any]:
    if not history:
        return []
    if CHATBOT_USES_MESSAGES:
        normalized: List[Any] = []
        for item in history:
            if isinstance(item, dict) and "role" in item and "content" in item:
                normalized.append({"role": str(item["role"]), "content": str(item["content"])})
            elif hasattr(item, "role") and hasattr(item, "content"):
                normalized.append({"role": str(item.role), "content": str(item.content)})
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                normalized.append({"role": "user", "content": str(item[0])})
                normalized.append({"role": "assistant", "content": str(item[1])})
        return normalized
    # tuple format
    tuples: List[Any] = []
    for item in history:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            tuples.append((str(item[0]), str(item[1])))
        elif isinstance(item, dict) and "role" in item and "content" in item:
            if item["role"] == "user":
                tuples.append((str(item["content"]), ""))
            elif item["role"] == "assistant" and tuples:
                prev = tuples[-1][0]
                tuples[-1] = (prev, str(item["content"]))
    return tuples


def _render_history(history: List[Any]) -> List[Any]:
    if CHATBOT_USES_MESSAGES:
        rendered: List[Any] = []
        for item in history:
            if isinstance(item, dict) and "role" in item and "content" in item:
                rendered.append({"role": str(item["role"]), "content": str(item["content"])})
            elif hasattr(item, "role") and hasattr(item, "content"):
                rendered.append({"role": str(item.role), "content": str(item.content)})
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                rendered.append({"role": "user", "content": str(item[0])})
                rendered.append({"role": "assistant", "content": str(item[1])})
        return rendered

    tuples: List[Any] = []
    for item in history:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            tuples.append((str(item[0]), str(item[1])))
        elif isinstance(item, dict) and "role" in item and "content" in item:
            if item["role"] == "user":
                tuples.append((str(item["content"]), ""))
            elif item["role"] == "assistant":
                if tuples:
                    prev = tuples[-1][0]
                    tuples[-1] = (prev, str(item["content"]))
                else:
                    tuples.append(("", str(item["content"])))
        elif hasattr(item, "role") and hasattr(item, "content"):
            if item.role == "user":
                tuples.append((str(item.content), ""))
            elif item.role == "assistant":
                if tuples:
                    prev = tuples[-1][0]
                    tuples[-1] = (prev, str(item.content))
                else:
                    tuples.append(("", str(item.content)))
    return tuples


async def handle_query(
    message: str,
    chat_history: List[Any],
    selected_files: List[str],
    doc_types: List[str],
    tags: str,
    date_start: str,
    date_end: str,
    low_quality: bool,
    outdated: bool,
    primary_source: bool,
    answer_style: str,
    strict_mode: bool,
    top_k: int,
    weight_semantic: float,
    weight_bm25: float,
    weight_graph: float,
    enable_graph: bool,
) -> Tuple[List[Any], str, List[Dict[str, object]], Dict[str, object], object]:
    if not message.strip():
        import gradio as gr
        yield _render_history(chat_history), "Please enter a question.", [], rag.last_debug, gr.update(visible=False)
        return

    async with _lock:
        await _ensure_init()
        rag.update_runtime_options(
            {
                "top_k_semantic": int(top_k),
                "answer_style": answer_style,
                "strict_mode": bool(strict_mode),
                "enable_graph": bool(enable_graph),
                "weights": {"semantic": weight_semantic, "bm25": weight_bm25, "graph": weight_graph},
            }
        )
        filters = _build_filters(
            selected_files,
            doc_types,
            tags,
            date_start,
            date_end,
            low_quality,
            outdated,
            primary_source,
        )
        chat_history = _normalize_history(chat_history)
        chat_history = _append_user_turn(chat_history, message)
        status = "Working..."
        import gradio as gr
        yield _render_history(chat_history), status, [], rag.last_debug, gr.update(visible=True)

        try:
            answer = await rag.query(message, filters=filters)
            sources = rag.get_last_sources()
        except Exception as exc:
            answer = f"Error: {exc}"
            sources = []

        _update_last_answer(chat_history, "")
        for i in range(1, len(answer) + 1, 120):
            _update_last_answer(chat_history, answer[:i])
            yield _render_history(chat_history), "Streaming...", sources, rag.last_debug, gr.update(visible=True)
        yield _render_history(chat_history), "Ready.", sources, rag.last_debug, gr.update(visible=False)
        return


async def handle_ingest(
    files: List[str],
    doc_type: str,
    tags: str,
    quality_score: float,
    low_quality: bool,
    outdated: bool,
    primary_source: bool,
) -> Tuple[str, object, object, object]:
    if not files:
        import gradio as gr
        return "No files selected.", gr.update(), gr.update(), gr.update()
    async with _lock:
        await _ensure_init()
        for path in files:
            await rag.ingest_pdf(
                path,
                doc_type=doc_type or "pdf",
                tags=tags or "",
                quality_score=quality_score,
                flags={
                    "low_quality": low_quality,
                    "outdated": outdated,
                    "primary_source": primary_source,
                },
            )
        choices = await _get_file_choices()
        doc_type_choices = await _get_doc_type_choices()
        import gradio as gr
        return (
            f"Ingested {len(files)} file(s).",
            gr.update(choices=choices, value=[]),
            gr.update(choices=choices, value=[]),
            gr.update(choices=doc_type_choices),
        )


async def handle_refresh_files() -> Tuple[object, object, object]:
    choices = await _get_file_choices()
    doc_type_choices = await _get_doc_type_choices()
    import gradio as gr
    update_files = gr.update(choices=choices)
    update_doc_types = gr.update(choices=doc_type_choices)
    return update_files, update_files, update_doc_types


async def handle_delete(selected_files: List[str]) -> Tuple[str, object, object]:
    file_ids = _parse_file_ids(selected_files)
    if not file_ids:
        import gradio as gr
        return "No files selected.", gr.update(), gr.update()
    async with _lock:
        await _ensure_init()
        rag.delete_files(file_ids)
        choices = await _get_file_choices()
        doc_type_choices = await _get_doc_type_choices()
        import gradio as gr
        return (
            f"Deleted {len(file_ids)} file(s).",
            gr.update(choices=choices, value=[]),
            gr.update(choices=choices, value=[]),
        )


async def handle_update_metadata(
    selected_files: List[str],
    doc_type: str,
    tags: str,
    quality_score: float,
    low_quality: bool,
    outdated: bool,
    primary_source: bool,
) -> str:
    file_ids = _parse_file_ids(selected_files)
    if not file_ids:
        return "No files selected."
    async with _lock:
        await _ensure_init()
        rag.update_file_metadata(
            file_ids,
            doc_type=doc_type or None,
            tags=tags or None,
            quality_score=quality_score,
            flag_low_quality=low_quality,
            flag_outdated=outdated,
            flag_primary_source=primary_source,
        )
    return "Updated metadata."


async def handle_refresh_sessions() -> object:
    choices = await _get_session_choices()
    import gradio as gr
    return gr.update(choices=choices)


async def handle_new_session(name: str) -> Tuple[str, object]:
    async with _lock:
        await _ensure_init()
        rag.create_session(name or None)
        choices = await _get_session_choices()
        import gradio as gr
        return "Session created.", gr.update(choices=choices)


async def handle_select_session(choice: str) -> str:
    session_id = _parse_session(choice)
    if not session_id:
        return "No session selected."
    async with _lock:
        await _ensure_init()
        rag.set_session(session_id)
    return "Session selected."


async def handle_refresh_topics() -> object:
    choices = await _get_topic_choices()
    import gradio as gr
    return gr.update(choices=choices)


async def handle_vote_topic(choice: str, delta: int) -> str:
    if not choice:
        return "No topic selected."
    topic_id = int(choice.split("|", 1)[0].strip())
    async with _lock:
        await _ensure_init()
        rag.vote_topic(topic_id, delta)
    return "Vote recorded."


async def handle_refresh_models() -> Tuple[object, object, object, object]:
    await _ensure_init()
    models = rag.list_models()
    import gradio as gr
    return (
        gr.update(choices=models),
        gr.update(choices=models),
        gr.update(choices=models),
        gr.update(choices=models),
    )


async def handle_set_models(router: str, synthesizer: str, embedder: str, vision: str) -> str:
    async with _lock:
        await _ensure_init()
        rag.set_models(router=router, synthesizer=synthesizer, embedder=embedder, vision=vision)
    return "Models updated."


def handle_positive() -> str:
    rag.record_feedback(1.0)
    return "Recorded positive feedback."


def handle_negative() -> str:
    rag.record_feedback(-1.0)
    return "Recorded negative feedback."


def _create_chatbot(gr):
    global CHATBOT_USES_MESSAGES
    chat = gr.Chatbot(label="Conversation", height=520)
    data_model = getattr(chat, "data_model", None)
    CHATBOT_USES_MESSAGES = getattr(data_model, "__name__", "") == "ChatbotDataMessages"
    return chat


def build_ui():
    try:
        import gradio as gr
    except ModuleNotFoundError:
        print("Gradio is not installed. Run: pip install -r requirements.txt")
        sys.exit(1)

    css = """
    :root { --anvitha-font: 'Segoe UI', 'Inter', system-ui, -apple-system, sans-serif; }
    .gradio-container { font-family: var(--anvitha-font); font-size: 15px; }
    h1, h2, h3 { letter-spacing: 0.2px; }
    .anvitha-spinner { display: flex; align-items: center; gap: 10px; }
    .anvitha-spinner .dot {
        width: 12px; height: 12px; border-radius: 50%;
        background: #f97316; animation: anvitha-pulse 0.9s infinite alternate;
    }
    @keyframes anvitha-pulse { from { opacity: 0.4; transform: scale(0.9); } to { opacity: 1; transform: scale(1.1); } }
    """

    with gr.Blocks(title="ANVITHA RAG", css=css) as demo:
        gr.Markdown("# ANVITHA RAG")
        gr.Markdown("Local adaptive RAG with conversation memory and self-review.")

        with gr.Tabs():
            with gr.Tab("Chat"):
                gr.Markdown("Upload PDFs in the Files tab, then ask questions here.")
                with gr.Row():
                    with gr.Column(scale=3):
                        chat = _create_chatbot(gr)
                        message = gr.Textbox(label="Your question")
                        with gr.Row():
                            send_btn = gr.Button("Send")
                            positive_btn = gr.Button("Helpful")
                            negative_btn = gr.Button("Unhelpful")
                        status = gr.Textbox(label="Status", interactive=False)
                        spinner = gr.HTML(
                            "<div class='anvitha-spinner'><div class='dot'></div><div class='dot'></div><div class='dot'></div><span>Thinking...</span></div>",
                            visible=False,
                        )
                    with gr.Column(scale=2):
                        file_selector = gr.CheckboxGroup(label="Use these files (empty = all)")
                        use_all_btn = gr.Button("Use all files")
                        with gr.Accordion("Sources (optional)", open=False):
                            sources = gr.Dataframe(
                                headers=["file_id", "page_num", "chunk_id", "chunk_type", "score", "preview"],
                                label="Sources",
                                interactive=False,
                            )
                        with gr.Accordion("Debug (optional)", open=False):
                            debug = gr.JSON(label="Debug")


            with gr.Tab("Files"):
                with gr.Row():
                    upload_files = gr.File(label="PDF files", file_count="multiple", type="filepath")
                    ingest_btn = gr.Button("Ingest")

                file_selector_manage = gr.CheckboxGroup(label="Select files")
                with gr.Row():
                    delete_btn = gr.Button("Delete selected")
                    refresh_files_btn = gr.Button("Refresh files")

                gr.Markdown("### Metadata (optional)")
                doc_type_input = gr.Dropdown(
                    label="Doc type",
                    choices=["", "report", "paper", "article", "book", "chapter", "slides", "notes", "policy", "manual", "other"],
                    value="report",
                    allow_custom_value=True,
                )
                tags_input = gr.Textbox(label="Tags (comma-separated)")
                quality_score = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="Quality score")
                low_quality_flag = gr.Checkbox(label="Low quality")
                outdated_flag = gr.Checkbox(label="Outdated")
                primary_source_flag = gr.Checkbox(label="Primary source")
                update_meta_btn = gr.Button("Update metadata for selected files")
                files_status = gr.Textbox(label="Status", interactive=False)


            with gr.Tab("Advanced"):
                with gr.Accordion("Filters", open=False):
                    doc_types = gr.CheckboxGroup(label="Doc types")
                    tags = gr.Textbox(label="Tags (comma-separated)")
                    date_start = gr.Textbox(label="Start date (YYYY-MM-DD)")
                    date_end = gr.Textbox(label="End date (YYYY-MM-DD)")
                    low_quality = gr.Checkbox(label="Low quality only")
                    outdated = gr.Checkbox(label="Outdated only")
                    primary_source = gr.Checkbox(label="Primary source only")

                with gr.Accordion("Answer Controls", open=False):
                    answer_style = gr.Dropdown(
                        choices=[
                            "concise",
                            "step-by-step",
                            "bullet-summary",
                            "full-explanation",
                            "detailed",
                            "easy-to-follow",
                        ],
                        value="concise",
                        label="Answer style",
                    )
                    strict_mode = gr.Checkbox(value=True, label="Strict grounding")
                    enable_graph = gr.Checkbox(value=False, label="Enable graph retrieval")
                    top_k = gr.Slider(1, 20, value=10, step=1, label="Top-K chunks")
                    weight_semantic = gr.Slider(0.0, 1.0, value=0.6, step=0.05, label="Semantic weight")
                    weight_bm25 = gr.Slider(0.0, 1.0, value=0.25, step=0.05, label="BM25 weight")
                    weight_graph = gr.Slider(0.0, 1.0, value=0.15, step=0.05, label="Graph weight")

                with gr.Accordion("Sessions", open=False):
                    session_selector = gr.Dropdown(label="Session")
                    refresh_sessions_btn = gr.Button("Refresh sessions")
                    session_name = gr.Textbox(label="New session name")
                    new_session_btn = gr.Button("Create session")
                    select_session_btn = gr.Button("Select session")
                    session_status = gr.Textbox(label="Status", interactive=False)


                with gr.Accordion("Topics", open=False):
                    topic_selector = gr.Dropdown(label="Topic")
                    refresh_topics_btn = gr.Button("Refresh topics")
                    vote_up_btn = gr.Button("Upvote topic")
                    vote_down_btn = gr.Button("Downvote topic")
                    topic_status = gr.Textbox(label="Status", interactive=False)
                    vote_up_delta = gr.State(1)
                    vote_down_delta = gr.State(-1)


                with gr.Accordion("Models", open=False):
                    router_model = gr.Dropdown(label="Router model")
                    synthesizer_model = gr.Dropdown(label="Synthesizer model")
                    embedder_model = gr.Dropdown(label="Embedder model")
                    vision_model = gr.Dropdown(label="Vision model")
                    refresh_models_btn = gr.Button("Refresh local models")
                    set_models_btn = gr.Button("Apply models")
                    models_status = gr.Textbox(label="Status", interactive=False)


        send_btn.click(
            handle_query,
            inputs=[
                message,
                chat,
                file_selector,
                doc_types,
                tags,
                date_start,
                date_end,
                low_quality,
                outdated,
                primary_source,
                answer_style,
                strict_mode,
                top_k,
                weight_semantic,
                weight_bm25,
                weight_graph,
                enable_graph,
            ],
            outputs=[chat, status, sources, debug, spinner],
        )
        positive_btn.click(handle_positive, outputs=[status])
        negative_btn.click(handle_negative, outputs=[status])

        use_all_btn.click(lambda: [], outputs=[file_selector])

        ingest_btn.click(
            handle_ingest,
            inputs=[
                upload_files,
                doc_type_input,
                tags_input,
                quality_score,
                low_quality_flag,
                outdated_flag,
                primary_source_flag,
            ],
            outputs=[files_status, file_selector_manage, file_selector, doc_types],
        )
        refresh_files_btn.click(handle_refresh_files, outputs=[file_selector_manage, file_selector, doc_types])
        delete_btn.click(handle_delete, inputs=[file_selector_manage], outputs=[files_status, file_selector_manage, file_selector])
        update_meta_btn.click(
            handle_update_metadata,
            inputs=[
                file_selector_manage,
                doc_type_input,
                tags_input,
                quality_score,
                low_quality_flag,
                outdated_flag,
                primary_source_flag,
            ],
            outputs=[files_status],
        )

        refresh_sessions_btn.click(handle_refresh_sessions, outputs=[session_selector])
        new_session_btn.click(handle_new_session, inputs=[session_name], outputs=[session_status, session_selector])
        select_session_btn.click(handle_select_session, inputs=[session_selector], outputs=[session_status])

        refresh_topics_btn.click(handle_refresh_topics, outputs=[topic_selector])
        vote_up_btn.click(handle_vote_topic, inputs=[topic_selector, vote_up_delta], outputs=[topic_status])
        vote_down_btn.click(handle_vote_topic, inputs=[topic_selector, vote_down_delta], outputs=[topic_status])

        refresh_models_btn.click(handle_refresh_models, outputs=[router_model, synthesizer_model, embedder_model, vision_model])
        set_models_btn.click(handle_set_models, inputs=[router_model, synthesizer_model, embedder_model, vision_model], outputs=[models_status])

        demo.load(handle_refresh_files, outputs=[file_selector_manage, file_selector, doc_types])
        demo.load(handle_refresh_sessions, outputs=[session_selector])
        demo.load(handle_refresh_topics, outputs=[topic_selector])
        demo.load(handle_refresh_models, outputs=[router_model, synthesizer_model, embedder_model, vision_model])

    return demo


def _start_server(port: int, share: bool, block: bool, inbrowser: bool) -> None:
    demo = build_ui()
    demo.launch(
        server_port=port,
        share=share,
        inbrowser=inbrowser,
        prevent_thread_lock=not block,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ANVITHA RAG UI.")
    parser.add_argument("--desktop", action="store_true", help="Open in a desktop window (pywebview)")
    args = parser.parse_args()

    ui_cfg = rag.config.get("ui", {})
    port = int(ui_cfg.get("port", 7860))
    share = bool(ui_cfg.get("share", False))

    if args.desktop:
        try:
            import webview
        except ModuleNotFoundError:
            print("pywebview is not installed. Run: pip install pywebview")
            sys.exit(1)

        thread = threading.Thread(target=_start_server, args=(port, share, False, False), daemon=True)
        thread.start()

        url = f"http://127.0.0.1:{port}"
        for _ in range(30):
            time.sleep(0.2)

        webview.create_window("ANVITHA RAG", url, width=1200, height=800)
        webview.start()
        return

    _start_server(port, share, True, not share)


if __name__ == "__main__":
    main()

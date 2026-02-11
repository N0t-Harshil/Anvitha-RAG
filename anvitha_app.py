import sys
import threading
import time

from anvitha import build_ui, rag


def _start_server(port: int) -> None:
    demo = build_ui()
    demo.launch(server_port=port, share=False, inbrowser=False, prevent_thread_lock=True)


def main() -> None:
    print("Note: you can also run the desktop window using: python anvitha.py --desktop")
    try:
        import webview
    except ModuleNotFoundError:
        print("pywebview is not installed. Run: pip install pywebview")
        sys.exit(1)

    ui_cfg = rag.config.get("ui", {})
    port = int(ui_cfg.get("port", 7860))

    thread = threading.Thread(target=_start_server, args=(port,), daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"
    for _ in range(30):
        time.sleep(0.2)

    webview.create_window("ANVITHA RAG", url, width=1200, height=800)
    webview.start()


if __name__ == "__main__":
    main()

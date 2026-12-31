/* The screen's only link to the program: the old request paths, answered by Rust. */
(function () {
  try {
    const theme = localStorage.getItem("anvitha-theme");
    if (theme) document.documentElement.dataset.theme = theme;
  } catch (e) { /* storage blocked */ }

  const { invoke, Channel } = window.__TAURI__.core;
  const fail = (e) => { throw e instanceof Error ? e : new Error(String(e)); };

  function api(path, opts = {}) {
    return invoke("api", { method: opts.method || "GET", path, body: opts.body || null }).catch(fail);
  }

  async function stream(path, opts, onEvent) {
    const channel = new Channel();
    channel.onmessage = onEvent;
    if (path === "/api/chat") {
      const { question, session_id: sessionId, style } = JSON.parse(opts.body);
      const run = invoke("chat", { question, sessionId, style, onEvent: channel }).catch(fail);
      const stopped = new Promise((_, reject) => opts.signal.addEventListener("abort", () => {
        channel.onmessage = () => {};
        invoke("stop");
        reject(new DOMException("Stopped", "AbortError"));
      }, { once: true }));
      return Promise.race([run, stopped]);
    }
    const build = /^\/api\/files\/(\d+)\/build$/.exec(path);
    if (build) return invoke("build", { fileId: Number(build[1]), onEvent: channel }).catch(fail);
    const names = [];
    for (const file of opts.body.getAll("files")) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      names.push(await invoke("upload", bytes, { headers: { name: encodeURIComponent(file.name) } }).catch(fail));
    }
    return invoke("ingest", { names, onEvent: channel }).catch(fail);
  }

  // Links to original files and to web pages open through the program.
  document.addEventListener("click", (ev) => {
    const a = ev.target.closest("a[href]");
    if (!a) return;
    const href = a.getAttribute("href");
    const original = /^\/api\/originals\/([^#]+)(?:#page=(\d+))?$/.exec(href);
    let call = null;
    if (original) call = invoke("open_original", { name: decodeURIComponent(original[1]), page: original[2] ? Number(original[2]) : null });
    else if (/^https?:\/\//.test(href)) call = invoke("open_url", { url: href });
    if (!call) return;
    ev.preventDefault();
    call.catch((e) => {
      const toast = document.getElementById("toast");
      toast.textContent = String(e);
      toast.className = "toast show bad";
      setTimeout(() => (toast.className = "toast"), 6000);
    });
  });

  window.Bridge = { api, stream };
})();

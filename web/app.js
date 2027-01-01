/* ANVITHA front end. No framework, no build step. */
(function () {
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const esc = MD.esc;
  const main = $("#main");

  const state = {
    sessionId: null,
    style: "concise",
    styles: ["concise", "detailed", "bullets", "step-by-step", "simple"],
    topics: [],
    sources: [],
    sessions: [],
    titleToPath: new Map(),
    graph: null,
    busy: false,
    abort: null,
    vaultTab: "topics",
    vaultSort: "az",
    health: null,
  };

  const store = {
    get(k, d) { try { return localStorage.getItem(k) || d; } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* storage blocked */ } },
  };
  state.style = store.get("anvitha-style", state.style);
  state.vaultSort = store.get("anvitha-sort", state.vaultSort);

  // ---------------------------------------------------------------- api
  const { api, stream } = window.Bridge;

  function toast(msg, bad) {
    const t = $("#toast");
    t.textContent = msg;
    t.className = "toast show" + (bad ? " bad" : "");
    clearTimeout(toast.t);
    toast.t = setTimeout(() => (t.className = "toast"), bad ? 6000 : 2600);
  }

  async function copyText(text) {
    try { await navigator.clipboard.writeText(text); toast("Copied."); }
    catch (e) { toast("Copy is blocked in this browser.", true); }
  }

  async function refreshStatus() {
    try {
      const s = await api("/api/status");
      state.sessionId = state.sessionId || s.session_id;
      $("#statusbar").innerHTML = s.llm
        ? `<span>Model <b>${esc(s.llm)}</b></span><span><b>${s.stats.topics}</b> topics · <b>${s.stats.files}</b> files</span>`
        : `<span>No model selected. Open Settings.</span>`;
      return s;
    } catch (e) { return null; }
  }

  async function loadTopics() {
    const d = await api("/api/vault/topics");
    state.topics = d.topics;
    state.sources = d.sources;
    state.titleToPath = new Map();
    d.topics.forEach((t) => state.titleToPath.set(t.title.toLowerCase(), t.path));
    d.sources.forEach((s) => state.titleToPath.set(s.title.toLowerCase(), s.path));
    state.titleToPath.set("log", "log.md");
    state.titleToPath.set("connections", "connections.md");
    state.titleToPath.set("index", "index.md");
    state.titleToPath.set("backbone", "backbone.md");
    state.titleToPath.set("learn", "learn.md");
    return d;
  }

  function linkKnown(target) { return state.titleToPath.has(target.toLowerCase()); }

  async function openLink(target) {
    let path = state.titleToPath.get(target.toLowerCase());
    if (!path) {
      try { path = (await api(`/api/vault/resolve?target=${encodeURIComponent(target)}`)).path; } catch (e) { path = null; }
    }
    if (path) location.hash = "#vault/" + encodeURIComponent(path);
    else toast(`No note called “${target}” yet.`);
  }

  document.addEventListener("click", (ev) => {
    const a = ev.target.closest("a.wikilink");
    if (a) { ev.preventDefault(); if (!a.classList.contains("missing")) openLink(a.dataset.link); }
  });

  function skeleton(lines = 4) {
    return `<div class="skeleton" aria-hidden="true">${Array.from({ length: lines }, (_, i) => `<i style="width:${92 - (i % 3) * 18}%"></i>`).join("")}</div>`;
  }

  function relDay(stamp) {
    if (!stamp) return "Older";
    const d = new Date(stamp.replace(" ", "T"));
    const today = new Date(); today.setHours(0, 0, 0, 0);
    const diff = Math.round((today - new Date(d.getFullYear(), d.getMonth(), d.getDate())) / 86400000);
    if (diff <= 0) return "Today";
    if (diff === 1) return "Yesterday";
    if (diff < 7) return "This week";
    return "Older";
  }

  // ---------------------------------------------------------------- router
  const views = { chat: viewChat, vault: viewVault, library: viewLibrary, log: viewLog, settings: viewSettings };
  let cleanup = null;
  let vaultOpen = null;

  function route() {
    const [name, ...rest] = (location.hash.slice(1) || "chat").split("/");
    const view = views[name] ? name : "chat";
    $$(".rail a[data-view]").forEach((a) => {
      if (a.dataset.view === view) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    const arg = rest.length ? decodeURIComponent(rest.join("/")) : "";
    if (view === "vault" && main.dataset.view === "vault" && arg && vaultOpen) { vaultOpen(arg); return; }
    if (state.abort && view !== "chat") { state.abort.abort(); }
    if (cleanup) { cleanup(); cleanup = null; }
    main.dataset.view = view;
    views[view](arg);
  }
  window.addEventListener("hashchange", route);

  // ---------------------------------------------------------------- theme
  function toggleTheme() {
    const cur = document.documentElement.dataset.theme
      || "light";
    const next = cur === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    store.set("anvitha-theme", next);
    if (state.graph) state.graph.redraw();
  }
  $("#themeToggle").addEventListener("click", toggleTheme);

  // ================================================================ COMMAND PALETTE
  const palette = { open: false, items: [], index: 0 };

  function paletteItems() {
    const items = [
      { group: "Go to", label: "Chat", hint: "Ask your vault", go: () => (location.hash = "#chat") },
      { group: "Go to", label: "Vault", hint: "Browse notes", go: () => (location.hash = "#vault") },
      { group: "Go to", label: "Graph", hint: "See how topics link", go: () => { state.vaultTab = "graph"; location.hash = "#vault"; if (main.dataset.view === "vault") route(); } },
      { group: "Go to", label: "Library", hint: "Add or remove files", go: () => (location.hash = "#library") },
      { group: "Go to", label: "Log", hint: "Change history", go: () => (location.hash = "#log") },
      { group: "Go to", label: "Settings", hint: "Models and API keys", go: () => (location.hash = "#settings") },
      { group: "Actions", label: "New chat", hint: "Start a fresh conversation", go: newChat },
      { group: "Actions", label: "Switch theme", hint: "Light or dark", go: toggleTheme },
    ];
    state.topics.forEach((t) => items.push({ group: "Topics", label: t.title, hint: `${t.facts} facts · ${t.sources.join(", ")}`, go: () => (location.hash = "#vault/" + encodeURIComponent(t.path)) }));
    state.sources.forEach((s) => items.push({ group: "Sources", label: s.title.replace(/^Source - /, ""), hint: "Source note", go: () => (location.hash = "#vault/" + encodeURIComponent(s.path)) }));
    state.sessions.forEach((s) => items.push({ group: "Chats", label: s.name || "Chat", hint: `${s.turns} message${s.turns === 1 ? "" : "s"} · ${relDay(s.last_used).toLowerCase()}`, go: () => (location.hash = "#chat/" + s.session_id) }));
    return items;
  }

  function score(label, q) {
    const l = label.toLowerCase();
    if (!q) return 1;
    if (l.startsWith(q)) return 3;
    if (l.includes(q)) return 2;
    let i = 0;
    for (const ch of l) if (ch === q[i]) i++;
    return i === q.length ? 1 : 0;
  }

  async function openPalette() {
    if (palette.open) return;
    palette.open = true;
    const box = $("#palette");
    box.hidden = false;
    box.innerHTML = `<div class="palette-card" role="dialog" aria-label="Search">
      <input class="palette-input" id="palInput" placeholder="Jump to a topic, source, chat or page…" autocomplete="off" aria-label="Search">
      <div class="palette-list" id="palList" role="listbox"></div>
      <div class="palette-foot"><span>↑↓ to move</span><span>Enter to open</span><span>Esc to close</span></div></div>`;
    if (!state.topics.length) await loadTopics().catch(() => null);
    if (!state.sessions.length) state.sessions = await api("/api/sessions").catch(() => []);
    const input = $("#palInput");
    const paint = () => {
      const q = input.value.trim().toLowerCase();
      palette.items = paletteItems().map((it) => ({ ...it, s: score(it.label, q) })).filter((it) => it.s > 0)
        .sort((a, b) => b.s - a.s).slice(0, 40);
      palette.index = Math.min(palette.index, Math.max(0, palette.items.length - 1));
      let group = "";
      $("#palList").innerHTML = palette.items.map((it, i) => {
        const head = it.group !== group ? `<div class="palette-group">${esc((group = it.group))}</div>` : "";
        return `${head}<button type="button" class="palette-item ${i === palette.index ? "on" : ""}" data-i="${i}" role="option" aria-selected="${i === palette.index}"><span>${esc(it.label)}</span><small>${esc(it.hint || "")}</small></button>`;
      }).join("") || `<p class="muted" style="padding:12px 16px">Nothing matches.</p>`;
      const on = $(".palette-item.on"); if (on) on.scrollIntoView({ block: "nearest" });
    };
    input.addEventListener("input", () => { palette.index = 0; paint(); });
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") { e.preventDefault(); palette.index = Math.min(palette.items.length - 1, palette.index + 1); paint(); }
      else if (e.key === "ArrowUp") { e.preventDefault(); palette.index = Math.max(0, palette.index - 1); paint(); }
      else if (e.key === "Enter") { e.preventDefault(); const it = palette.items[palette.index]; if (it) { closePalette(); it.go(); } }
    });
    $("#palList").addEventListener("click", (e) => {
      const b = e.target.closest(".palette-item");
      if (b) { const it = palette.items[Number(b.dataset.i)]; closePalette(); it.go(); }
    });
    box.addEventListener("mousedown", (e) => { if (e.target === box) closePalette(); });
    paint();
    input.focus();
  }

  function closePalette() {
    palette.open = false;
    const box = $("#palette");
    box.hidden = true;
    box.innerHTML = "";
  }

  $("#searchBtn").addEventListener("click", openPalette);
  document.addEventListener("keydown", (e) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); palette.open ? closePalette() : openPalette(); }
    else if (e.key === "Escape") {
      if (palette.open) closePalette();
      else { const c = $(".chat.show-sources"); if (c) c.classList.remove("show-sources"); }
    } else if (e.key === "/" && !typing && main.dataset.view === "chat") { e.preventDefault(); const q = $("#q"); if (q) q.focus(); }
  });

  // ================================================================ CHAT
  async function newChat() {
    const d = await api("/api/sessions", { method: "POST", body: {} });
    state.sessionId = d.session_id;
    location.hash = "#chat/" + d.session_id;
  }

  async function viewChat(arg) {
    if (arg) state.sessionId = arg;
    main.innerHTML = `
      <section class="chat">
        <aside class="sessions" aria-label="Chats">
          <button class="btn" id="newChat" type="button">New chat</button>
          <input class="input small" id="sessionFilter" type="search" placeholder="Filter chats" aria-label="Filter chats">
          <div id="sessionList">${skeleton(6)}</div>
        </aside>
        <div class="thread">
          <div id="health"></div>
          <div class="messages" id="messages"><div class="messages-inner" id="msgs">${skeleton(5)}</div></div>
          <div class="composer">
            <form id="ask">
              <label for="q" class="sr-only">Ask your vault</label>
              <textarea id="q" rows="1" placeholder="Ask anything about your files…" title="Enter sends · Shift+Enter starts a new line" autocomplete="off"></textarea>
              <select id="style" aria-label="Answer style">${state.styles.map((s) => `<option ${s === state.style ? "selected" : ""}>${s}</option>`).join("")}</select>
              <button class="btn primary" id="send" type="submit">Ask</button>
            </form>
          </div>
        </div>
        <aside class="sources" id="sources" aria-label="Sources"></aside>
      </section>`;
    const q = $("#q");
    q.addEventListener("input", () => { q.style.height = ""; q.style.height = Math.max(52, Math.min(200, q.scrollHeight)) + "px"; });
    q.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#ask").requestSubmit(); } });
    $("#style").addEventListener("change", (e) => { state.style = e.target.value; store.set("anvitha-style", state.style); });
    $("#ask").addEventListener("submit", (e) => {
      e.preventDefault();
      if (state.busy) { if (state.abort) state.abort.abort(); return; }
      send(q.value);
    });
    $("#newChat").addEventListener("click", newChat);
    $("#sessionFilter").addEventListener("input", paintSessions);
    renderSources([], []);
    const status = await refreshStatus();
    if (!state.sessionId && status) state.sessionId = status.session_id;
    await Promise.all([renderSessions(), loadTopics().catch(() => null), checkHealth()]);
    await renderHistory();
    q.focus();
  }

  async function checkHealth() {
    try { state.health = await api("/api/health"); } catch (e) { state.health = null; }
    const box = $("#health");
    if (!box) return;
    const h = state.health;
    if (!h || h.ok) { box.innerHTML = ""; return; }
    box.innerHTML = `<div class="banner" role="alert">
      <div><strong>Anvitha can't answer yet.</strong> ${h.problems.map((p) => esc(p.message)).join(" ")}</div>
      <div class="banner-actions">
        ${h.problems.filter((p) => p.fix).map((p) => `<button type="button" class="code-chip" data-copy="${esc(p.fix)}" title="Copy command">${esc(p.fix)}</button>`).join("")}
        <a class="btn small" href="#settings">Open Settings</a>
        <button type="button" class="btn small ghost" id="recheck">Check again</button>
      </div></div>`;
    box.querySelectorAll("[data-copy]").forEach((b) => b.addEventListener("click", () => copyText(b.dataset.copy)));
    $("#recheck").addEventListener("click", checkHealth);
  }

  async function renderSessions() {
    state.sessions = await api("/api/sessions");
    paintSessions();
  }

  function paintSessions() {
    const box = $("#sessionList");
    if (!box) return;
    const f = ($("#sessionFilter") || { value: "" }).value.toLowerCase();
    const list = state.sessions.filter((s) => !f || (s.name || "").toLowerCase().includes(f));
    let group = "";
    box.innerHTML = list.map((s) => {
      const g = relDay(s.last_used);
      const head = g !== group ? `<h3 class="session-group">${(group = g)}</h3>` : "";
      return `${head}<div class="session ${s.session_id === state.sessionId ? "active" : ""}" data-id="${s.session_id}">
        <a href="#chat/${s.session_id}" title="${esc(s.name || "Chat")} (double-click to rename)">${esc(s.name || "Chat")}</a>
        <button type="button" data-del="${s.session_id}" aria-label="Delete chat ${esc(s.name || "")}">✕</button>
      </div>`;
    }).join("") || `<p class="muted small-note">No chats match.</p>`;
    box.onclick = async (e) => {
      const id = e.target.dataset && e.target.dataset.del;
      if (!id) return;
      if (!confirm("Delete this chat? Its messages are removed; your vault is not affected.")) return;
      await api(`/api/sessions/${id}`, { method: "DELETE" });
      if (id === state.sessionId) { state.sessionId = null; const s = await refreshStatus(); state.sessionId = s && s.session_id; }
      renderSessions(); renderHistory();
    };
    box.ondblclick = (e) => {
      const row = e.target.closest(".session");
      if (!row) return;
      e.preventDefault();
      const link = row.querySelector("a");
      const input = document.createElement("input");
      input.className = "input small rename";
      input.value = link.textContent;
      link.replaceWith(input);
      input.focus(); input.select();
      const done = async (save) => {
        if (save && input.value.trim()) {
          await api(`/api/sessions/${row.dataset.id}`, { method: "PATCH", body: { name: input.value.trim() } });
          toast("Chat renamed.");
        }
        renderSessions();
      };
      input.addEventListener("keydown", (k) => { if (k.key === "Enter") done(true); if (k.key === "Escape") done(false); });
      input.addEventListener("blur", () => done(true), { once: true });
    };
  }

  async function renderHistory() {
    const box = $("#msgs");
    if (!box) return;
    const turns = state.sessionId ? await api(`/api/sessions/${state.sessionId}/messages`).catch(() => []) : [];
    if (state.busy) return; // a question was sent while history was loading; don't overwrite it
    if (!turns.length) { box.innerHTML = welcome(); bindSuggestions(); return; }
    box.innerHTML = "";
    turns.forEach((t) => {
      box.insertAdjacentHTML("beforeend", `<div class="msg-user">${esc(t.user_query)}</div>`);
      const el = document.createElement("div");
      el.className = "msg-bot";
      box.appendChild(el);
      paintAnswer(el, t);
    });
    const last = turns[turns.length - 1];
    renderSources(last.citations || [], last.notes || []);
    scrollDown(true);
  }

  function welcome() {
    if (!state.topics.length) {
      return `<div class="welcome"><h2>Your vault is empty</h2>
        <p>Add PDFs, Office files, LaTeX or text files in Library. Anvitha reads each one, splits it into topics and links them into a vault of notes. Then ask questions here, and every answer cites the page it came from.</p>
        <ol class="steps"><li>Add a file in Library</li><li>Wait while each section is read</li><li>Ask a question here</li></ol>
        <a class="btn primary" href="#library">Add files</a></div>`;
    }
    const pick = [...state.topics].sort((a, b) => b.facts - a.facts).slice(0, 3);
    return `<div class="welcome"><h2>Ask your vault</h2>
      <p>${state.topics.length} topics from ${state.sources.length} source${state.sources.length === 1 ? "" : "s"}. Answers use only these notes, are checked against them, and cite the original pages.</p>
      <div class="suggestions">${pick.map((t) => `<button class="suggestion" type="button" data-q="What does my vault say about ${esc(t.title)}?">What does my vault say about ${esc(t.title)}?<small>${t.facts} facts · ${esc(t.sources.join(", "))}</small></button>`).join("")}</div></div>`;
  }

  function bindSuggestions() {
    $$(".suggestion").forEach((b) => b.addEventListener("click", () => send(b.dataset.q)));
  }

  function scrollDown(force) {
    const m = $("#messages");
    if (!m) return;
    const near = m.scrollHeight - m.scrollTop - m.clientHeight < 160;
    if (force || near) m.scrollTop = m.scrollHeight;
  }

  const unit = (kind) => (kind === "pdf" ? "page" : kind === "slides" ? "slide" : "part");

  function citeButton(n, sources) {
    const s = sources[n - 1];
    if (!s) return "";
    const where = s.page ? ` ${unit(s.kind)} ${s.page}` : "";
    return `<button type="button" class="cite" data-n="${n}" title="${esc(s.file + where)}">${n}</button>`;
  }

  function noteChips(notes, linked) {
    if (!notes || !notes.length) return "";
    return `<div class="notes-used" aria-label="Notes used">${notes.map((n) => linked
      ? `<button type="button" class="note-chip" data-path="${esc(n.path)}">${esc(n.title)}</button>`
      : `<span class="note-chip">${esc(n.title)}</span>`).join("")}</div>`;
  }

  function paintAnswer(el, t) {
    const { answer: text, citations = [], notes = [], id: cid, feedback, latency_ms: ms, model, removed = [] } = t;
    const sources = [];
    citations.forEach((c) => { sources[c.n - 1] = c; });
    const refused = (text || "").startsWith("Your vault doesn't cover");
    const check = refused ? "" : removed.length
      ? `<button type="button" class="check warn" aria-expanded="false">Checked: ${removed.length} unsupported part${removed.length === 1 ? "" : "s"} removed</button>`
      : (citations.length ? `<span class="check ok">Checked against your vault</span>` : "");
    const meta = cid ? `<div class="msg-meta">
        ${check}
        <span class="meta-spacer"></span>
        <button type="button" class="btn small ghost ${feedback > 0 ? "chosen" : ""}" data-fb="1" aria-pressed="${feedback > 0}">Helpful</button>
        <button type="button" class="btn small ghost ${feedback < 0 ? "chosen" : ""}" data-fb="-1" aria-pressed="${feedback < 0}">Not helpful</button>
        <button type="button" class="btn small ghost" data-teach aria-expanded="false">Wrong? Teach it</button>
        <button type="button" class="btn small ghost" data-copyans>Copy</button>
        ${citations.length ? `<button type="button" class="btn small ghost show-src">Sources</button>` : ""}
        ${ms ? `<span class="muted">${(ms / 1000).toFixed(1)}s${model ? " · " + esc(model.replace(/ \(.*\)$/, "")) : ""}</span>` : ""}
      </div>
      <form class="teach" hidden><label class="field"><span>What is the right answer?</span><textarea class="input" rows="3" maxlength="2000" required></textarea></label>
        <div><button class="btn small" type="submit">Remember this</button></div></form>
      ${removed.length ? `<div class="removed" hidden><p>These parts of the model's draft were not supported by your vault, so they were removed:</p><ul>${removed.map((r) => `<li>${esc(r)}</li>`).join("")}</ul></div>` : ""}` : "";
    el.innerHTML = noteChips(notes, true)
      + `<div class="prose">${MD.render(text || "", { frontmatter: false, known: linkKnown, cites: (n) => citeButton(n, sources) })}</div>` + meta;
    el.querySelectorAll(".note-chip").forEach((b) => b.addEventListener("click", () => (location.hash = "#vault/" + encodeURIComponent(b.dataset.path))));
    el.querySelectorAll(".cite").forEach((b) => b.addEventListener("click", () => { renderSources(citations, notes); flashSource(Number(b.dataset.n)); }));
    el.querySelectorAll("[data-fb]").forEach((b) => b.addEventListener("click", async () => {
      await api("/api/feedback", { method: "POST", body: { conversation_id: Number(cid), score: Number(b.dataset.fb) } });
      el.querySelectorAll("[data-fb]").forEach((x) => { x.classList.toggle("chosen", x === b); x.setAttribute("aria-pressed", String(x === b)); });
      toast(Number(b.dataset.fb) > 0 ? "Thanks. Those notes will rank higher." : "Noted. Those notes will rank lower.");
    }));
    const teach = el.querySelector("[data-teach]");
    if (teach) {
      const form = el.querySelector(".teach");
      teach.addEventListener("click", () => {
        form.hidden = !form.hidden;
        teach.setAttribute("aria-expanded", String(!form.hidden));
        if (!form.hidden) form.querySelector("textarea").focus();
      });
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        try {
          await api("/api/correct", { method: "POST", body: { conversation_id: Number(cid), text: form.querySelector("textarea").value } });
          form.hidden = true;
          teach.setAttribute("aria-expanded", "false");
          toast("Remembered. Ask again and you'll get your answer.");
        } catch (err) { toast(String(err.message || err), true); }
      });
    }
    const copy = el.querySelector("[data-copyans]");
    if (copy) copy.addEventListener("click", () => {
      const refs = citations.map((c) => `[${c.n}] ${c.file}${c.page ? `, ${unit(c.kind)} ${c.page}` : ""}`).join("\n");
      copyText(text + (refs ? "\n\nSources:\n" + refs : ""));
    });
    const warn = el.querySelector(".check.warn");
    if (warn) warn.addEventListener("click", () => {
      const box = el.querySelector(".removed");
      box.hidden = !box.hidden;
      warn.setAttribute("aria-expanded", String(!box.hidden));
    });
    const ss = el.querySelector(".show-src");
    if (ss) ss.addEventListener("click", () => { renderSources(citations, notes); $(".chat").classList.toggle("show-sources"); });
  }

  function renderSources(citations, notes) {
    const box = $("#sources");
    if (!box) return;
    if (!citations.length && !notes.length) {
      box.innerHTML = `<h2 class="pane-title">Sources</h2><p class="muted">Each answer lists the notes it used and the original pages it cites. Click a numbered citation to see the exact passage.</p>`;
      return;
    }
    box.innerHTML = `
      <button type="button" class="btn small ghost close-src" aria-label="Close sources">Close</button>
      ${notes.length ? `<h2 class="pane-title">Notes used</h2><div class="notes-used">${notes.map((n) => `<a class="note-chip" href="#vault/${encodeURIComponent(n.path)}">${esc(n.title)}</a>`).join("")}</div>` : ""}
      <h2 class="pane-title" style="margin-top:18px">Cited pages</h2>
      ${citations.map((c) => {
        const where = c.page ? `${unit(c.kind)} ${c.page}` : "";
        const href = `/api/originals/${encodeURIComponent(c.file)}${c.page && c.kind === "pdf" ? "#page=" + c.page : ""}`;
        return `<div class="source" id="src-${c.n}">
          <div class="source-head"><span class="cite">${c.n}</span><span><b>${esc(c.file)}</b> <span class="muted">${where}</span></span></div>
          ${c.excerpt ? `<blockquote>${esc(c.excerpt)}</blockquote>` : ""}
          ${c.available ? `<a href="${href}" target="_blank" rel="noopener">Open ${where || "file"}</a>` : `<span class="muted">Original file not kept</span>`}
        </div>`;
      }).join("") || `<p class="muted">This answer has no citations.</p>`}`;
    const close = box.querySelector(".close-src");
    if (close) close.addEventListener("click", () => $(".chat").classList.remove("show-sources"));
  }

  function flashSource(n) {
    const el = $("#src-" + n);
    if (!el) return;
    $(".chat").classList.add("show-sources");
    el.scrollIntoView({ block: "nearest", behavior: "smooth" });
    el.classList.add("flash");
    setTimeout(() => el.classList.remove("flash"), 1600);
  }

  function setBusy(busy) {
    state.busy = busy;
    const b = $("#send");
    if (!b) return;
    b.textContent = busy ? "Stop" : "Ask";
    b.classList.toggle("primary", !busy);
    b.classList.toggle("stop", busy);
  }

  async function send(question) {
    question = (question || "").trim();
    if (!question || state.busy) return;
    const q = $("#q"); q.value = ""; q.style.height = "";
    setBusy(true);
    state.abort = new AbortController();
    const box = $("#msgs");
    if (box.querySelector(".welcome, .skeleton")) box.innerHTML = "";
    box.insertAdjacentHTML("beforeend", `<div class="msg-user">${esc(question)}</div>`);
    const el = document.createElement("div");
    el.className = "msg-bot";
    const think = thinker();
    const body = document.createElement("div");
    think.step("Searching your files", PHRASES.search);
    el.append(think.node, body);
    box.appendChild(el);
    scrollDown(true);
    let text = "", notes = [], frame = 0;
    const paint = () => {
      frame = 0;
      body.innerHTML = noteChips(notes, false) + (text
        ? `<div class="prose caret">${MD.render(text, { frontmatter: false, known: linkKnown, cites: (n) => `<span class="cite">${n}</span>` })}</div>`
        : "");
      scrollDown();
    };
    const kind = (message) => /^Reading/.test(message) ? PHRASES.read : /^Writing/.test(message) ? PHRASES.write
      : /^Checking/.test(message) ? PHRASES.check : PHRASES.search;
    try {
      await stream("/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: state.abort.signal,
        body: JSON.stringify({ question, session_id: state.sessionId, style: state.style }),
      }, (ev) => {
        if (ev.type === "status") { think.step(ev.message, kind(ev.message)); scrollDown(); }
        else if (ev.type === "notes") { notes = ev.notes; paint(); }
        else if (ev.type === "token") { text += ev.text; if (!frame) frame = requestAnimationFrame(paint); }
        else if (ev.type === "done") {
          if (frame) cancelAnimationFrame(frame);
          state.sessionId = ev.session_id;
          paintAnswer(el, { answer: ev.answer, citations: ev.citations, notes: ev.notes, id: ev.conversation_id, latency_ms: ev.latency_ms, removed: ev.removed || [] });
          renderSources(ev.citations, ev.notes);
          renderSessions();
        } else if (ev.type === "error") {
          el.innerHTML = `<p class="error-msg">${esc(ev.error)}</p>`;
        }
      });
    } catch (e) {
      if (e.name === "AbortError") {
        if (frame) cancelAnimationFrame(frame);
        el.innerHTML = noteChips(notes, false) + (text ? `<div class="prose">${MD.render(text, { frontmatter: false })}</div>` : "")
          + `<p class="muted stopped">Stopped. This answer was not checked or saved.</p>`;
      } else el.innerHTML = `<p class="error-msg">${esc(e.message)}</p>`;
    } finally {
      think.stop();
      state.abort = null;
      setBusy(false);
      scrollDown();
      refreshStatus();
    }
  }

  // ------------------------------------------------ live status
  // Each set of phrases belongs to a step the engine has reported, so the words never run ahead of the work.
  const PHRASES = {
    search: ["Looking through your files", "Matching the question to passages", "Following the notes"],
    read: ["Gathering the passages", "Lining up the sources"],
    write: ["Thinking", "Putting it together", "Wording the answer", "Writing it out"],
    check: ["Checking each sentence against your files"],
    open: ["Opening the file", "Reading the pages"],
    extract: ["Reading closely", "Picking out the topics", "Noting the facts", "Still reading"],
    merge: ["Filing the facts", "Merging with what you already have"],
    link: ["Connecting related topics", "Writing summaries", "Tying lines to their sources"],
  };
  function thinker() {
    const node = document.createElement("div");
    node.className = "think";
    node.innerHTML = `<ol class="think-done"></ol><div class="stage"><span class="spin" aria-hidden="true"></span>
      <span class="think-now" aria-hidden="true"></span><span class="think-secs" aria-hidden="true"></span>
      <span class="sr" role="status"></span></div>`;
    const part = (c) => node.querySelector(c);
    const started = Date.now();
    let label = "", words = [], since = started, shown = false;
    const draw = () => {
      if (node.isConnected) shown = true;
      else if (shown) return clearInterval(timer);
      const word = words[Math.floor((Date.now() - since) / 2200) % words.length] || "";
      const now = part(".think-now");
      if (now.textContent !== word) now.textContent = word;
      const secs = Math.floor((Date.now() - started) / 1000);
      part(".think-secs").textContent = secs >= 2 ? `${secs}s` : "";
    };
    const timer = setInterval(draw, 200);
    return {
      node,
      step(name, phrases) {
        if (name === label) return;
        if (label) part(".think-done").insertAdjacentHTML("beforeend", `<li>${esc(label)}</li>`);
        label = name; words = phrases; since = Date.now();
        part(".sr").textContent = name;
        draw();
      },
      stop() { clearInterval(timer); node.remove(); },
    };
  }

  // ================================================================ VAULT
  async function viewVault(arg) {
    main.innerHTML = `
      <section class="vault" id="vault">
        <div class="vault-list">
          <div class="vault-list-head">
            <input class="input" id="filter" type="search" placeholder="Filter topics" aria-label="Filter topics">
            <div class="vault-tabs">
              <button class="btn small" type="button" data-tab="topics">Notes</button>
              <button class="btn small" type="button" data-tab="graph">Graph</button>
              <select class="input small" id="sort" aria-label="Sort topics">
                <option value="az">A–Z</option><option value="facts">Most facts</option><option value="recent">Recently updated</option><option value="sources">Most sources</option>
              </select>
            </div>
          </div>
          <div class="topic-list" id="topicList">${skeleton(8)}</div>
        </div>
        <div class="note-view" id="noteView">${skeleton(10)}</div>
        <aside class="vault-side" id="vaultSide"></aside>
      </section>`;
    await loadTopics();
    const list = $("#topicList");
    $("#sort").value = state.vaultSort;
    const sorters = {
      az: (a, b) => a.title.localeCompare(b.title),
      facts: (a, b) => b.facts - a.facts,
      recent: (a, b) => (b.updated || "").localeCompare(a.updated || ""),
      sources: (a, b) => b.sources.length - a.sources.length || b.facts - a.facts,
    };
    let currentPath = null;
    const paintList = () => {
      const f = $("#filter").value.toLowerCase();
      const topics = state.topics.filter((t) => !f || t.title.toLowerCase().includes(f) || (t.summary || "").toLowerCase().includes(f))
        .sort(sorters[state.vaultSort] || sorters.az);
      const current = currentPath || "";
      list.innerHTML = `
        <a class="topic-item ${current === "index.md" ? "active" : ""}" href="#vault/index.md">Index<span>Start here</span></a>
        <a class="topic-item ${current === "backbone.md" ? "active" : ""}" href="#vault/backbone.md">Backbone<span>The map of your files</span></a>
        <a class="topic-item ${current === "learn.md" ? "active" : ""}" href="#vault/learn.md">Lessons<span>What you corrected</span></a>
        <a class="topic-item ${current === "connections.md" ? "active" : ""}" href="#vault/connections.md">Connections<span>What your files share</span></a>
        <a class="topic-item ${current === "log.md" ? "active" : ""}" href="#vault/log.md">Log<span>Every change, newest last</span></a>
        <h3>Topics (${topics.length})</h3>
        ${topics.map((t) => `<a class="topic-item ${current === t.path ? "active" : ""}" href="#vault/${encodeURIComponent(t.path)}">${esc(t.title)}<span>${t.facts} facts · ${t.sources.length} source${t.sources.length === 1 ? "" : "s"}${t.sources.length > 1 ? " · merged" : ""}</span></a>`).join("") || `<p class="muted small-note">No topics yet. <a href="#library">Add a file</a>.</p>`}
        <h3>Sources (${state.sources.length})</h3>
        ${state.sources.map((s) => `<a class="topic-item ${current === s.path ? "active" : ""}" href="#vault/${encodeURIComponent(s.path)}">${esc(s.title.replace(/^Source - /, ""))}</a>`).join("")}`;
    };
    $("#filter").addEventListener("input", () => { paintList(); if (state.graph) state.graph.search($("#filter").value); });
    $("#sort").addEventListener("change", (e) => { state.vaultSort = e.target.value; store.set("anvitha-sort", state.vaultSort); paintList(); });
    $$("[data-tab]").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));

    function pressTab(tab) {
      state.vaultTab = tab;
      $$("[data-tab]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.tab === tab)));
      $("#vault").classList.toggle("graph-mode", tab === "graph");
    }

    function setTab(tab, focusId) {
      pressTab(tab);
      if (tab === "graph") showGraph(focusId);
      else { if (state.graph) { state.graph.destroy(); state.graph = null; } openNote(currentPath || "index.md"); }
    }

    async function openNote(path) {
      currentPath = path;
      if (state.vaultTab === "graph") { if (state.graph) { state.graph.destroy(); state.graph = null; } pressTab("topics"); }
      paintList();
      const view = $("#noteView");
      if (!view) return;
      view.className = "note-view";
      let note;
      try { note = await api(`/api/vault/note?path=${encodeURIComponent(path)}`); }
      catch (e) { view.innerHTML = `<div class="empty"><h2>Note not found</h2><p>${esc(e.message)}</p></div>`; return; }
      const t = state.topics.find((x) => x.path === path);
      view.innerHTML = `
        <div class="note-tools">
          ${t ? `<button class="btn small ghost" id="inGraph" type="button">Show in graph</button>` : ""}
          <button class="btn small ghost" id="copyPath" type="button" title="Copy the note's path in the vault">Copy path</button>
          ${note.editable ? `<button class="btn small" id="edit" type="button">Edit</button>` : ""}
        </div>
        <article class="note-paper prose">${MD.render(note.content, { known: linkKnown })}</article>`;
      view.scrollTop = 0;
      const edit = $("#edit");
      if (edit) edit.addEventListener("click", () => editNote(note));
      $("#copyPath").addEventListener("click", () => copyText("data/vault/" + path));
      const ig = $("#inGraph");
      if (ig) ig.addEventListener("click", () => setTab("graph", t.title));
      const side = $("#vaultSide");
      side.innerHTML = `
        <h2 class="pane-title">Linked from</h2>
        <ul>${note.backlinks.map((b) => `<li><a href="#vault/${encodeURIComponent(b.path)}">${esc(b.title)}</a></li>`).join("") || `<li class="muted">No backlinks yet</li>`}</ul>
        ${t ? `<h2 class="pane-title">Original files</h2><ul>${t.sources.map((s) => `<li><a href="/api/originals/${encodeURIComponent(s)}" target="_blank" rel="noopener">${esc(s)}</a></li>`).join("")}</ul>
        <h2 class="pane-title">Ask about it</h2><ul><li><a href="#chat" id="askAbout">Ask a question about ${esc(t.title)}</a></li></ul>` : ""}`;
      const askAbout = $("#askAbout");
      if (askAbout) askAbout.addEventListener("click", () => setTimeout(() => { const q = $("#q"); if (q) { q.value = `What does my vault say about ${t.title}?`; q.focus(); } }, 300));
    }

    function editNote(note) {
      const view = $("#noteView");
      view.innerHTML = `
        <div class="note-tools">
          <span class="muted" style="margin-right:auto">Edits are saved to the Markdown file and recorded in the log. Ctrl+S saves.</span>
          <button class="btn small ghost" id="cancel" type="button">Cancel</button>
          <button class="btn small primary" id="save" type="button">Save note</button>
        </div>
        <div class="note-paper"><textarea class="input note-editor" id="editor" spellcheck="true" aria-label="Note Markdown">${esc(note.content)}</textarea></div>`;
      const editor = $("#editor");
      editor.focus();
      const save = async () => {
        try {
          const r = await api("/api/vault/note", { method: "PUT", body: { path: note.path, content: editor.value } });
          toast(r.changed ? `Saved and logged: ${r.added} line(s) added, ${r.removed} removed.` : "No changes to save.");
          await loadTopics();
          openNote(note.path);
        } catch (e) { toast(e.message, true); }
      };
      editor.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); save(); } });
      $("#cancel").addEventListener("click", () => openNote(note.path));
      $("#save").addEventListener("click", save);
    }

    async function showGraph(focusId) {
      paintList();
      const view = $("#noteView");
      view.className = "graph-wrap";
      view.innerHTML = `<canvas id="graph" aria-label="Graph of topics and source files"></canvas>
        <div class="graph-legend"><span>◆ backbone, index, lessons</span><span><i></i>topic</span><span><i class="src"></i>source file</span><span>scroll to zoom · drag to move · type in the filter to highlight</span></div>`;
      const data = await api("/api/vault/graph");
      if (!data.nodes.length) { view.className = "note-view"; view.innerHTML = `<div class="empty"><h2>Nothing to draw yet</h2><p>Add files in Library to grow the vault.</p><a class="btn primary" href="#library">Add files</a></div>`; return; }
      state.graph = VaultGraph($("#graph"), data, (n) => { location.hash = "#vault/" + encodeURIComponent(n.path); });
      if ($("#filter").value) state.graph.search($("#filter").value);
      if (focusId) setTimeout(() => state.graph && state.graph.focus(focusId), 50);
    }

    vaultOpen = (path) => openNote(path);
    cleanup = () => { if (state.graph) { state.graph.destroy(); state.graph = null; } vaultOpen = null; };
    if (arg) { pressTab("topics"); openNote(arg); }
    else if (state.vaultTab === "graph") { pressTab("graph"); showGraph(); }
    else { pressTab("topics"); openNote("index.md"); }
  }

  // ================================================================ LIBRARY
  const STAGES = { reading: ["Reading the file", "open"], sections: ["Reading the sections", "extract"],
    extracting: ["Reading the sections", "extract"], merging: ["Merging into the vault", "merge"], summaries: ["Linking notes", "link"] };

  async function viewLibrary() {
    main.innerHTML = `
      <section class="view">
        <div class="view-head"><div><h1 class="view-title">Library</h1>
          <p>Your original files. Each one is kept unchanged and read into topic notes. Topics that appear in several files are merged into one note.</p></div></div>
        <label class="dropzone" id="drop">
          <input type="file" id="file" multiple accept=".pdf,.docx,.xlsx,.xls,.ods,.csv,.pptx,.tex,.txt,.md,.markdown" hidden>
          <strong>Drop PDF, Word, Excel, CSV, PowerPoint, LaTeX or text files here</strong>
          <span>or click to choose files · the same file is never added twice</span>
        </label>
        <div id="progress"></div>
        <div id="fileTable">${skeleton(4)}</div>
      </section>`;
    const drop = $("#drop");
    drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files); });
    $("#file").addEventListener("change", (e) => upload(e.target.files));
    paintFiles();
  }

  async function paintFiles() {
    const files = await api("/api/files");
    const box = $("#fileTable");
    if (!box) return;
    if (!files.length) { box.innerHTML = `<div class="empty"><h2>No files yet</h2><p>Add your first file above. On a laptop CPU with the default small model, each ~400-word section takes roughly 15–40 seconds to read.</p></div>`; return; }
    const total = files.reduce((a, f) => ({ pages: a.pages + (f.total_pages || 0), topics: a.topics + (f.topics || 0), facts: a.facts + (f.facts || 0) }), { pages: 0, topics: 0, facts: 0 });
    box.innerHTML = `<p class="muted totals">${files.length} file${files.length === 1 ? "" : "s"} · ${total.pages} pages · ${total.facts} facts extracted</p>
      <table class="files">
      <thead><tr><th>File</th><th class="num hide-sm">Pages</th><th class="num hide-sm">Sections</th><th class="num">Topics</th><th class="num hide-sm">Facts</th><th class="num hide-sm">Read in</th><th>Status</th><th><span class="sr-only">Actions</span></th></tr></thead>
      <tbody>${files.map((f) => `<tr>
        <td class="name"><span class="kind kind-${esc(f.kind || "pdf")}">${esc(f.filename.split(".").pop().slice(0, 4).toUpperCase())}</span>${esc(f.filename)}<small>${esc(f.uploaded_at || "")}${f.model ? " · " + esc(f.model) : ""}</small></td>
        <td class="num hide-sm">${f.total_pages ?? ""}</td>
        <td class="num hide-sm">${f.sections ?? ""}</td>
        <td class="num">${f.topics ?? ""}</td>
        <td class="num hide-sm">${f.facts ?? ""}</td>
        <td class="num hide-sm">${f.ingest_seconds ? fmtSecs(f.ingest_seconds) : ""}</td>
        <td><span class="badge ${esc(f.status === "ready" && !f.topics ? "error" : f.status || "")}" title="${esc(f.error || (f.status === "ready" && !f.topics ? "No topics were found" : ""))}">${f.status === "ready" && !f.topics ? "No topics" : statusLabel(f.status)}</span></td>
        <td class="actions">
          ${f.original_available ? `<a class="btn small ghost" href="/api/originals/${encodeURIComponent(f.stored_name)}" target="_blank" rel="noopener">Open</a>` : ""}
          ${f.status === "ready" ? `<a class="btn small ghost" href="#vault/${encodeURIComponent("sources/Source - " + f.filename.replace(/\.[^.]+$/, "") + ".md")}">Notes</a>` : ""}
          ${f.status === "legacy" || f.status === "error" || (f.status === "ready" && !f.topics) ? `<button class="btn small" type="button" data-build="${f.id}">${f.status === "ready" ? "Try again" : "Build notes"}</button>` : ""}
          <button class="btn small ghost danger" type="button" data-delete="${f.id}" data-name="${esc(f.filename)}">Delete</button>
        </td></tr>`).join("")}</tbody></table>`;
    box.onclick = async (e) => {
      const del = e.target.dataset.delete, build = e.target.dataset.build;
      if (del) {
        if (!confirm(`Delete ${e.target.dataset.name}? Its facts are removed from every topic note, and notes left empty are deleted. This is recorded in the log.`)) return;
        try { const r = await api(`/api/files/${del}`, { method: "DELETE" }); toast(`Deleted ${r.deleted}. ${r.notes_changed} note(s) updated.`); }
        catch (err) { toast(err.message, true); }
        paintFiles(); refreshStatus();
      }
      if (build) runIngest(`/api/files/${build}/build`, { method: "POST" }, "Building notes");
    };
  }

  function statusLabel(s) { return { ready: "In vault", legacy: "Old format", processing: "Reading", error: "Failed" }[s] || (s || ""); }
  function fmtSecs(s) { s = Math.round(s); return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`; }

  function upload(fileList) {
    const files = [...fileList].filter((f) => /\.(pdf|docx|xlsx|xls|ods|csv|pptx|tex|txt|md|markdown)$/i.test(f.name));
    if (!files.length) { toast("That file type is not supported.", true); return; }
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    runIngest("/api/files", { method: "POST", body: fd }, `Adding ${files.length} file${files.length > 1 ? "s" : ""}`);
  }

  async function runIngest(url, opts, title) {
    const box = $("#progress");
    const started = Date.now();
    box.innerHTML = `<div class="progress"><div class="progress-head"><strong id="pTitle">${esc(title)}</strong><span class="muted" id="pTime">0s</span></div>
      <div id="pThink"></div>
      <div class="bar"><i id="pBar"></i></div><ol class="plog" id="pLog"></ol></div>`;
    const timer = setInterval(() => { const t = $("#pTime"); if (t) t.textContent = fmtSecs((Date.now() - started) / 1000); }, 1000);
    const log = (msg) => { const l = $("#pLog"); if (l) { l.insertAdjacentHTML("beforeend", `<li>${esc(msg)}</li>`); l.scrollTop = l.scrollHeight; } };
    let think = null, file = null;
    const stepTo = (stage, name) => {
      const found = STAGES[stage];
      if (!found) return;
      // A new file starts a fresh list of steps.
      if (!think || name !== file) { think?.stop(); think = thinker(); file = name; $("#pThink")?.replaceChildren(think.node); }
      think.step(found[0], PHRASES[found[1]]);
    };
    let errors = 0;
    try {
      await stream(url, opts, (ev) => {
        const bar = $("#pBar");
        if (ev.type === "progress") {
          stepTo(ev.stage, ev.file);
          const prefix = ev.count > 1 ? `${ev.file} (${ev.index}/${ev.count}): ` : "";
          if (ev.total && bar) {
            const base = ev.count ? (ev.index - 1) / ev.count : 0;
            const span = ev.count ? 1 / ev.count : 1;
            bar.style.width = `${Math.round((base + span * 0.9 * (ev.done / ev.total)) * 100)}%`;
          }
          if (ev.stage === "done" && bar && ev.count) bar.style.width = `${Math.round((ev.index / ev.count) * 100)}%`;
          if (ev.warning) { errors++; toast(ev.message, true); }
          if (ev.stage !== "extracting" || ev.done === ev.total || ev.done % 3 === 0) log(prefix + ev.message);
          const t = $("#pTitle"); if (t) t.textContent = prefix + (ev.message || title);
        } else if (ev.type === "error") { errors++; log(`Error${ev.file ? " in " + ev.file : ""}: ${ev.error}`); toast(ev.error, true); }
        else if (ev.type === "finished") {
          if (bar) bar.style.width = "100%";
          think?.stop();
          const t = $("#pTitle"); if (t) t.textContent = errors ? "Finished with errors" : `Done. The vault now has ${ev.stats.topics} topics.`;
        }
      });
    } catch (e) { toast(e.message, true); log(e.message); }
    think?.stop();
    clearInterval(timer);
    paintFiles();
    refreshStatus();
    loadTopics().catch(() => null);
  }

  // ================================================================ LOG
  async function viewLog() {
    main.innerHTML = `<section class="view"><div class="view-head"><div><h1 class="view-title">Log</h1>
      <p>Every change to the vault: when it happened, who made it (the system and its model, or you), and what was added or removed. Newest first. The same history lives in <a href="#vault/log.md">log.md</a>.</p></div>
      <div class="log-filters" role="group" aria-label="Filter log">
        ${["all", "ingest", "edit", "delete", "rebuild"].map((k) => `<button type="button" class="btn small ${k === "all" ? "on" : ""}" data-kind="${k}">${k === "all" ? "All" : k[0].toUpperCase() + k.slice(1)}</button>`).join("")}
      </div></div>
      <div class="timeline" id="timeline">${skeleton(6)}</div></section>`;
    await loadTopics().catch(() => null);
    const entries = await api("/api/vault/log");
    const paint = (kind) => {
      const list = entries.filter((e) => kind === "all" || e.kind === kind);
      $("#timeline").innerHTML = list.length ? list.map((e) => {
        const body = e.body.split("\n").filter((l) => !/^- \*\*by:\*\*/.test(l)).join("\n");
        return `<article class="entry k-${esc(e.kind)}">
          <div class="entry-head"><strong>${esc(e.subject)}</strong><span class="entry-kind">${esc(e.kind)}</span><time>${esc(e.time)}</time><span class="muted">by ${esc(e.actor)}</span></div>
          <div class="prose">${MD.render(body, { frontmatter: false, known: linkKnown })}</div></article>`;
      }).join("") : `<div class="empty"><h2>No changes here yet</h2><p>The log fills in as you add files and edit notes.</p></div>`;
    };
    $$(".log-filters [data-kind]").forEach((b) => b.addEventListener("click", () => {
      $$(".log-filters [data-kind]").forEach((x) => x.classList.toggle("on", x === b));
      paint(b.dataset.kind);
    }));
    paint("all");
  }

  // ================================================================ SETTINGS
  async function viewSettings() {
    main.innerHTML = `<section class="view"><div class="view-head"><div><h1 class="view-title">Settings</h1>
      <p>Choose the model that reads your files and writes answers, and the model that measures meaning (embeddings). Local models keep everything on this computer. Cloud providers need an API key, which is stored in the <code>.env</code> file next to the app.</p></div>
      <button class="btn" id="test" type="button">Test connection</button></div>
      <div id="testResult" class="test-result" style="margin-bottom:18px"></div>
      <div class="settings-grid" id="settings">${skeleton(8)}</div></section>`;
    const s = await api("/api/settings");
    const prov = (id) => s.providers.find((p) => p.id === id);
    const opt = (list, cur, filter) => list.filter(filter || (() => true)).map((p) => `<option value="${p.id}" ${p.id === cur ? "selected" : ""}>${esc(p.label)}${p.local ? " (local)" : ""}</option>`).join("");
    $("#settings").innerHTML = `
      <form class="panel" id="llmForm">
        <h2>Answer model</h2>
        <p>Reads every section of your files into topics, then writes the answers. Smaller models are faster; larger ones extract cleaner topics.</p>
        <label class="field"><span>Provider</span><select class="input" name="provider">${opt(s.providers, s.llm.provider)}</select></label>
        <label class="field"><span>Model</span><input class="input" name="model" list="llmModels" value="${esc(s.llm.model)}" autocomplete="off"><datalist id="llmModels"></datalist></label>
        <p class="model-count muted" data-count></p>
        <label class="field" data-baseurl><span>Base URL</span><input class="input" name="base_url" value="${esc(s.llm.base_url || "")}" placeholder="${esc(prov(s.llm.provider).base_url)}"></label>
        <div class="row" data-key><label class="field"><span data-keylabel>API key</span><input class="input" name="key" type="password" autocomplete="off"></label></div>
        <div class="row"><label class="field"><span>Timeout (seconds)</span><input class="input" name="timeout_seconds" type="number" min="30" value="${s.llm.timeout_seconds}"></label>
          <label class="field"><span>Parallel requests</span><input class="input" name="concurrency" type="number" min="1" max="16" value="${s.llm.concurrency}"></label></div>
        <div><button class="btn" type="submit">Save answer model</button></div>
      </form>
      <form class="panel" id="embForm">
        <h2>Embedding model</h2>
        <p>Turns topic notes, facts and questions into vectors so similar topics merge and the right notes are found. Changing it re-embeds the notes on the next question.</p>
        <label class="field"><span>Provider</span><select class="input" name="provider">${opt(s.providers, s.embedding.provider, (p) => p.embeddings)}</select></label>
        <label class="field"><span>Model</span><input class="input" name="model" list="embModels" value="${esc(s.embedding.model)}" autocomplete="off"><datalist id="embModels"></datalist></label>
        <p class="model-count muted" data-count></p>
        <label class="field" data-baseurl><span>Base URL</span><input class="input" name="base_url" value="${esc(s.embedding.base_url || "")}" placeholder="${esc(prov(s.embedding.provider).base_url)}"></label>
        <div class="row" data-key><label class="field"><span data-keylabel>API key</span><input class="input" name="key" type="password" autocomplete="off"></label></div>
        <div><button class="btn" type="submit">Save embedding model</button></div>
      </form>
      <form class="panel" id="ansForm">
        <h2>Answers</h2>
        <p>How Anvitha picks notes and writes answers.</p>
        <label class="field"><span>Default style</span><select class="input" name="style">${s.styles.map((x) => `<option ${x === s.answer.style ? "selected" : ""}>${x}</option>`).join("")}</select></label>
        <div class="row"><label class="field"><span>Notes per answer</span><input class="input" name="max_notes" type="number" min="1" max="6" value="${s.answer.max_notes}"></label>
          <label class="field"><span>Candidates to consider</span><input class="input" name="candidates" type="number" min="2" max="15" value="${s.answer.candidates}"></label></div>
        <label class="switch"><input type="checkbox" name="only_from_files" ${s.answer.only_from_files ? "checked" : ""}> Only answer when my files say so</label>
        ${s.checker.installed
          ? `<p class="muted">The answer checker is installed. It runs on this computer with any model.</p>`
          : `<p class="muted">This needs the answer checker (${s.checker.size_mb} MB, downloaded once from Hugging Face). Without it, ANVITHA relies on the chat model to say it does not know.</p>
        <div><button class="btn" type="button" id="getChecker">Download the answer checker</button></div>`}
        <label class="switch"><input type="checkbox" name="llm_pick" ${s.answer.llm_pick ? "checked" : ""}> Let the model choose which notes to read (one extra short call; best with larger models)</label>
        <div><button class="btn" type="submit">Save answer settings</button></div>
      </form>`;

    async function setupProvider(form, kind, datalistId) {
      const sel = form.provider;
      const sync = async () => {
        const p = prov(sel.value);
        form.querySelector("[data-baseurl]").style.display = p.local || !p.base_url ? "" : "none";
        form.querySelector("[data-baseurl] input").placeholder = p.base_url || "https://…/v1";
        const keyRow = form.querySelector("[data-key]");
        keyRow.style.display = p.key_env ? "" : "none";
        form.querySelector("[data-keylabel]").textContent = p.has_key ? `API key (${p.key_env} saved; leave empty to keep)` : `API key (${p.key_env || ""})`;
        const dl = $("#" + datalistId);
        const count = form.querySelector("[data-count]");
        dl.innerHTML = "";
        count.textContent = "Looking for models…";
        try {
          const r = await api(`/api/providers/${p.id}/models?base_url=${encodeURIComponent(form.base_url.value)}`);
          dl.innerHTML = r.models.map((m) => `<option value="${esc(m)}">`).join("");
          count.textContent = r.models.length ? `${r.models.length} models available. Start typing to pick one.` : (r.error || (p.key_env && !p.has_key ? "Add an API key to see the available models." : "No models found."));
        } catch (e) { count.textContent = ""; }
      };
      sel.addEventListener("change", () => {
        const p = prov(sel.value);
        form.model.value = kind === "llm" ? p.chat_model : p.embed_model;
        form.base_url.value = "";
        sync();
      });
      await sync();
    }
    setupProvider($("#llmForm"), "llm", "llmModels");
    setupProvider($("#embForm"), "embedding", "embModels");

    const save = (formId, section, fields) => $(formId).addEventListener("submit", async (e) => {
      e.preventDefault();
      const f = e.target;
      try {
        if (f.key && f.key.value.trim()) {
          await api("/api/settings/key", { method: "POST", body: { provider: f.provider.value, key: f.key.value.trim() } });
          f.key.value = "";
        }
        const patch = {};
        fields.forEach((k) => {
          const el = f[k];
          patch[k] = el.type === "checkbox" ? el.checked : el.type === "number" ? Number(el.value) : el.value.trim();
        });
        await api("/api/settings", { method: "PUT", body: { [section]: patch } });
        toast("Saved.");
        refreshStatus();
        if (section === "answer") { state.style = patch.style; store.set("anvitha-style", state.style); }
      } catch (err) { toast(err.message, true); }
    });
    save("#llmForm", "llm", ["provider", "model", "base_url", "timeout_seconds", "concurrency"]);
    save("#embForm", "embedding", ["provider", "model", "base_url"]);
    save("#ansForm", "answer", ["style", "max_notes", "candidates", "llm_pick", "only_from_files"]);
    $("#getChecker")?.addEventListener("click", async (e) => {
      const button = e.currentTarget;
      button.disabled = true;
      button.textContent = "Downloading, this can take a few minutes";
      try {
        await api("/api/settings/checker", { method: "POST" });
        viewSettings();
      } catch (err) {
        button.disabled = false;
        button.textContent = "Download failed. Try again";
        button.title = String(err.message || err);
      }
    });

    $("#test").addEventListener("click", async () => {
      const box = $("#testResult");
      box.innerHTML = `<div class="stage"><span class="pulse"></span>Testing…</div>`;
      try {
        const r = await api("/api/settings/test", { method: "POST" });
        const line = (name, x) => x.ok
          ? `<div class="ok">${name}: ${esc(x.model)} answered in ${x.ms} ms${x.dims ? ` (${x.dims} dimensions)` : ""}</div>`
          : `<div class="bad">${name}: ${esc(x.error)}</div>`;
        box.innerHTML = line("Answer model", r.llm) + line("Embedding model", r.embedding);
      } catch (e) { box.innerHTML = `<div class="bad">${esc(e.message)}</div>`; }
    });
  }

  // ---------------------------------------------------------------- start
  refreshStatus();
  route();
})();

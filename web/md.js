/* Tiny Markdown renderer for ANVITHA notes: headings, lists, emphasis, code, quotes,
   [[wikilinks]] (topics) and [[file.pdf#page=4|label]] (citations to originals). */
(function () {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const ORIGINAL = /\.(pdf|docx|xlsx|xls|ods|csv|pptx|tex|txt|md|markdown)$/i;

  function inline(text, opts) {
    let s = esc(text);
    const codes = [];
    s = s.replace(/`([^`]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
    s = s.replace(/\[\[([^\]|#]+)(#[^\]|]*)?(?:\|([^\]]*))?\]\]/g, (_, target, anchor, label) => {
      target = target.trim();
      const shown = label || target;
      if (ORIGINAL.test(target)) {
        const page = anchor && /#page=(\d+)/.exec(anchor);
        const href = `/api/originals/${encodeURIComponent(target)}${page ? "#page=" + page[1] : ""}`;
        return `<a class="pagelink" href="${href}" target="_blank" rel="noopener" title="Open ${esc(target)}${page ? " at page " + page[1] : ""}">${shown}</a>`;
      }
      const known = opts && opts.known ? opts.known(target) : true;
      return `<a class="wikilink${known ? "" : " missing"}" data-link="${esc(target)}" href="#">${shown}</a>`;
    });
    s = s.replace(/\(\s*((?:<a class="pagelink"[^>]*>[^<]*<\/a>\s*,?\s*)+)\)/g, (_, inner) => inner.replace(/,\s*/g, " "));
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
    s = s.replace(/(^|\W)_([^_\s][^_]*)_(?=\W|$)/g, "$1<em>$2</em>");
    s = s.replace(/~~([^~]+)~~/g, "<del>$1</del>");
    if (opts && opts.cites) {
      s = s.replace(/\[(\d{1,3})\]/g, (m, n) => opts.cites(Number(n)) || m);
    }
    s = s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${esc(codes[Number(i)])}</code>`);
    return s;
  }

  function frontmatter(src) {
    if (!src.startsWith("---")) return ["", src];
    const end = src.indexOf("\n---", 3);
    if (end < 0) return ["", src];
    const meta = {};
    src.slice(3, end).trim().split("\n").forEach((line) => {
      const i = line.indexOf(":");
      if (i < 0) return;
      let v = line.slice(i + 1).trim();
      try { v = JSON.parse(v); } catch (e) { /* keep raw */ }
      meta[line.slice(0, i).trim()] = v;
    });
    const show = [];
    if (meta.type) show.push(`<span><b>${esc(String(meta.type))}</b></span>`);
    if (Array.isArray(meta.aliases) && meta.aliases.length) show.push(`<span>also called <b>${esc(meta.aliases.join(", "))}</b></span>`);
    if (meta.pages) show.push(`<span><b>${esc(String(meta.pages))}</b> pages</span>`);
    if (meta.updated) show.push(`<span>updated <b>${esc(String(meta.updated))}</b></span>`);
    if (meta.added) show.push(`<span>added <b>${esc(String(meta.added))}</b></span>`);
    return [show.length ? `<div class="frontmatter">${show.join("")}</div>` : "", src.slice(end + 4)];
  }

  function render(src, opts) {
    opts = opts || {};
    let fm = "";
    if (opts.frontmatter !== false) [fm, src] = frontmatter(src || "");
    const lines = (src || "").replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let para = [];
    const stack = []; // open lists: {type, indent}
    let inCode = false, code = [];

    const flushPara = () => { if (para.length) { out.push(`<p>${inline(para.join(" "), opts)}</p>`); para = []; } };
    const closeLists = (indent) => {
      while (stack.length && stack[stack.length - 1].indent >= indent) out.push(`</li></${stack.pop().type}>`);
    };

    for (const raw of lines) {
      if (/^```/.test(raw)) {
        if (inCode) { out.push(`<pre><code>${esc(code.join("\n"))}</code></pre>`); code = []; inCode = false; }
        else { flushPara(); closeLists(0); inCode = true; }
        continue;
      }
      if (inCode) { code.push(raw); continue; }
      const line = raw.replace(/\t/g, "    ");
      if (!line.trim()) { flushPara(); continue; }
      let m;
      if ((m = /^(#{1,4})\s+(.*)$/.exec(line))) {
        flushPara(); closeLists(0);
        const lvl = Math.min(m[1].length, 3);
        out.push(`<h${lvl}>${inline(m[2], opts)}</h${lvl}>`);
        continue;
      }
      if (/^\s*(---|\*\*\*)\s*$/.test(line)) { flushPara(); closeLists(0); out.push("<hr>"); continue; }
      if ((m = /^>\s?(.*)$/.exec(line))) { flushPara(); closeLists(0); out.push(`<blockquote>${inline(m[1], opts)}</blockquote>`); continue; }
      if ((m = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/.exec(line))) {
        flushPara();
        const indent = m[1].length;
        const type = /\d/.test(m[2]) ? "ol" : "ul";
        const top = stack[stack.length - 1];
        if (!top || indent > top.indent) { out.push(`<${type}><li>`); stack.push({ type, indent }); }
        else {
          closeLists(indent + 1);
          const cur = stack[stack.length - 1];
          if (cur && cur.indent === indent) out.push("</li><li>");
          else { out.push(`<${type}><li>`); stack.push({ type, indent }); }
        }
        out.push(inline(m[3], opts));
        continue;
      }
      if (stack.length) { out.push(" " + inline(line.trim(), opts)); continue; }
      para.push(line.trim());
    }
    if (inCode) out.push(`<pre><code>${esc(code.join("\n"))}</code></pre>`);
    flushPara();
    closeLists(0);
    return fm + out.join("");
  }

  window.MD = { render, inline, esc };
})();

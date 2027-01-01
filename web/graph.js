/* Vault graph: a small force-directed layout on canvas, drawn like a star chart. */
(function () {
  function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

  function Graph(canvas, data, onOpen) {
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const nodes = data.nodes.map((n, i) => {
      const a = (i / Math.max(1, data.nodes.length)) * Math.PI * 2;
      const r = 120 + (i % 7) * 18;
      return { ...n, x: Math.cos(a) * r, y: Math.sin(a) * r, vx: 0, vy: 0, deg: 0 };
    });
    const byId = new Map(nodes.map((n) => [n.id, n]));
    const edges = data.edges.map((e) => ({ ...e, a: byId.get(e.source), b: byId.get(e.target) })).filter((e) => e.a && e.b);
    edges.forEach((e) => { e.a.deg++; e.b.deg++; });
    const neighbours = new Map(nodes.map((n) => [n.id, new Set()]));
    edges.forEach((e) => { neighbours.get(e.a.id).add(e.b.id); neighbours.get(e.b.id).add(e.a.id); });

    let view = { x: 0, y: 0, k: 1 };
    let hover = null, drag = null, panning = null, alpha = 1, raf = 0, autoFit = true, query = "", pinned = null;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    function radius(n) { return n.type === "hub" ? (n.id === "Backbone" ? 11 : 7) : n.type === "source" ? 6 : 3.5 + Math.min(9, Math.sqrt(n.size || 1) * 1.6); }

    function resize() {
      const r = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, r.width * dpr);
      canvas.height = Math.max(1, r.height * dpr);
      draw();
    }

    function step() {
      const N = nodes.length;
      for (let i = 0; i < N; i++) {
        const a = nodes[i];
        for (let j = i + 1; j < N; j++) {
          const b = nodes[j];
          let dx = a.x - b.x, dy = a.y - b.y;
          let d2 = dx * dx + dy * dy + 0.01;
          if (d2 > 160000) continue;
          const f = 1400 / d2;
          dx *= f; dy *= f;
          a.vx += dx; a.vy += dy; b.vx -= dx; b.vy -= dy;
        }
      }
      for (const e of edges) {
        const dx = e.b.x - e.a.x, dy = e.b.y - e.a.y;
        const d = Math.sqrt(dx * dx + dy * dy) || 1;
        const want = e.type === "map" ? 180 : e.type === "source" ? 110 : e.type === "link" ? 140 : 70;
        const f = (d - want) * 0.012;
        const fx = (dx / d) * f, fy = (dy / d) * f;
        e.a.vx += fx; e.a.vy += fy; e.b.vx -= fx; e.b.vy -= fy;
      }
      for (const n of nodes) {
        n.vx -= n.x * 0.004; n.vy -= n.y * 0.004;
        if (n === drag) continue;
        n.x += n.vx * alpha; n.y += n.vy * alpha;
        n.vx *= 0.6; n.vy *= 0.6;
      }
      alpha *= 0.985;
    }

    function toScreen(n) {
      const w = canvas.width / dpr, h = canvas.height / dpr;
      return [w / 2 + (n.x + view.x) * view.k, h / 2 + (n.y + view.y) * view.k];
    }

    function fit(w, h) {
      if (!autoFit || !nodes.length) return;
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (const n of nodes) { x0 = Math.min(x0, n.x); y0 = Math.min(y0, n.y); x1 = Math.max(x1, n.x); y1 = Math.max(y1, n.y); }
      const k = Math.min((w - 220) / Math.max(1, x1 - x0), (h - 120) / Math.max(1, y1 - y0), 1.6);
      view.k = Math.max(0.25, k);
      view.x = -(x0 + x1) / 2 - 40 / view.k;
      view.y = -(y0 + y1) / 2;
    }

    function draw() {
      const w = canvas.width / dpr, h = canvas.height / dpr;
      fit(w, h);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const line = css("--line"), cyan = css("--cyan"), amber = css("--amber"), ink = css("--ink"), ink3 = css("--ink-3");
      const focus = hover || pinned;
      const lit = focus ? neighbours.get(focus.id) : null;
      const matches = (n) => !query || n.id.toLowerCase().includes(query);

      ctx.lineWidth = 1;
      for (const e of edges) {
        const [x1, y1] = toScreen(e.a), [x2, y2] = toScreen(e.b);
        const on = focus && (e.a === focus || e.b === focus);
        const file = e.type === "source" || e.type === "link";
        ctx.strokeStyle = on ? (file ? amber : cyan) : e.type === "map" ? ink3 : e.type === "link" ? amber : line;
        ctx.globalAlpha = (focus && !on) || (query && !(matches(e.a) && matches(e.b))) ? 0.18 : e.type === "source" ? 0.55 : e.type === "map" ? 0.4 : e.type === "link" ? 0.5 : 0.9;
        ctx.setLineDash(e.type === "source" ? [3, 4] : []);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      }
      ctx.setLineDash([]);
      for (const n of nodes) {
        const [x, y] = toScreen(n);
        const r = radius(n) * Math.max(0.7, Math.min(1.6, view.k));
        const dim = (focus && n !== focus && !(lit && lit.has(n.id))) || !matches(n);
        ctx.globalAlpha = dim ? 0.3 : 1;
        ctx.fillStyle = n.type === "source" ? amber : n.type === "hub" ? ink : cyan;
        ctx.beginPath();
        if (n.type === "hub") { ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); }
        else if (n.type === "source") ctx.rect(x - r, y - r, r * 2, r * 2); else ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
        if (n === focus) { ctx.strokeStyle = ink; ctx.lineWidth = 1.5; ctx.stroke(); ctx.lineWidth = 1; }
        const showLabel = n === focus || (lit && lit.has(n.id)) || (query && matches(n)) || view.k > 1.15 || n.type === "source" || n.type === "hub" || (n.size || 0) >= 6 || nodes.length < 40;
        if (showLabel) {
          ctx.font = `${n.type === "topic" ? 400 : 600} 12px "Overpass Mono", monospace`;
          ctx.fillStyle = n === focus || n.type === "hub" ? ink : n.type === "source" ? amber : ink3;
          ctx.fillText(n.type === "source" ? n.id.replace(/^Source - /, "") : n.id, x + r + 5, y + 4);
        }
      }
      ctx.globalAlpha = 1;
    }

    function loop() {
      for (let i = 0; i < 2; i++) step();
      draw();
      if (alpha > 0.02 || drag) raf = requestAnimationFrame(loop); else raf = 0;
    }
    function kick(a) { alpha = Math.max(alpha, a); if (!raf) raf = requestAnimationFrame(loop); }

    function hit(ev) {
      const r = canvas.getBoundingClientRect();
      const mx = ev.clientX - r.left, my = ev.clientY - r.top;
      let best = null, bd = 14;
      for (const n of nodes) {
        const [x, y] = toScreen(n);
        const d = Math.hypot(x - mx, y - my);
        if (d < bd + radius(n)) { bd = d; best = n; }
      }
      return best;
    }

    canvas.addEventListener("pointermove", (ev) => {
      if (drag) {
        const r = canvas.getBoundingClientRect();
        drag.x = (ev.clientX - r.left - r.width / 2) / view.k - view.x;
        drag.y = (ev.clientY - r.top - r.height / 2) / view.k - view.y;
        drag.moved = true; kick(0.3); return;
      }
      if (panning) {
        view.x += (ev.clientX - panning.x) / view.k; view.y += (ev.clientY - panning.y) / view.k;
        panning = { x: ev.clientX, y: ev.clientY }; autoFit = false; draw(); return;
      }
      const h = hit(ev);
      if (h !== hover) { hover = h; canvas.style.cursor = h ? "pointer" : "grab"; draw(); }
    });
    canvas.addEventListener("pointerdown", (ev) => {
      canvas.setPointerCapture(ev.pointerId);
      const h = hit(ev);
      if (h) { drag = h; h.moved = false; } else panning = { x: ev.clientX, y: ev.clientY };
    });
    canvas.addEventListener("pointerup", () => {
      if (drag && !drag.moved && onOpen) onOpen(drag);
      drag = null; panning = null;
    });
    canvas.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      autoFit = false;
      view.k = Math.min(4, Math.max(0.25, view.k * (ev.deltaY < 0 ? 1.12 : 0.89)));
      draw();
    }, { passive: false });

    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    resize();
    if (reduce) { for (let i = 0; i < 400; i++) step(); alpha = 0; draw(); }
    else kick(1);

    function focusOn(id) {
      const n = byId.get(id);
      if (!n) return;
      pinned = n;
      if (alpha > 0.02) { for (let i = 0; i < 300; i++) step(); alpha = 0.02; }
      autoFit = false;
      const group = [n, ...[...neighbours.get(n.id)].map((id) => byId.get(id))];
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (const g of group) { x0 = Math.min(x0, g.x); y0 = Math.min(y0, g.y); x1 = Math.max(x1, g.x); y1 = Math.max(y1, g.y); }
      const w = canvas.width / dpr, h = canvas.height / dpr;
      view.k = Math.max(0.3, Math.min(1.6, (w - 260) / Math.max(1, x1 - x0), (h - 140) / Math.max(1, y1 - y0)));
      view.x = -(x0 + x1) / 2 - 50 / view.k;
      view.y = -(y0 + y1) / 2;
      draw();
    }
    function search(q) { query = (q || "").trim().toLowerCase(); pinned = null; draw(); }

    return { destroy() { ro.disconnect(); cancelAnimationFrame(raf); }, redraw: draw, focus: focusOn, search };
  }

  window.VaultGraph = Graph;
})();

// BibGallery image editor: pen, highlighter and text on top of an image, then save (overwrite).
// Used by the gallery (✎ on an image) and the PDF reader (Snip & mark).
//   bgEditImage(src, { title, onSave: async (blob) => {...}, type: "image/jpeg" | "image/png" })
(function () {
  const COLORS = [["#d0121b", "Red"], ["#1f1d1a", "Black"], ["#1f5fbf", "Blue"], ["#1f8a3a", "Green"], ["#f2c200", "Yellow"]];
  const HL_COLORS = { "#d0121b": "#ff6b6b", "#1f1d1a": "#9a9a9a", "#1f5fbf": "#7fb2ff", "#1f8a3a": "#7ddc8f", "#f2c200": "#ffe14d" };

  window.bgEditImage = function (src, opts = {}) {
    const type = opts.type || (/\.png(\?|$)/i.test(src) ? "image/png" : "image/jpeg");
    const ui = document.createElement("div");
    ui.className = "bgie";
    ui.innerHTML = `
      <div class="bgie-bar">
        <span class="bgie-title"></span>
        <span class="bgie-group">
          <button data-tool="pen" title="Pen (P)">${svg('<path d="M10.8 3.2l2 2L6 12l-2.7.7.7-2.7z"/>')}</button>
          <button data-tool="hl" title="Highlighter (H)">${svg('<path d="M4 12.5l1.5-3.5 5.5-5.5 2 2-5.5 5.5z"/><path d="M3 14h4"/>')}</button>
          <button data-tool="text" title="Text (T): click on the image, type, Enter">${svg('<path d="M3.5 4V3h9v1M8 3v10M6 13h4"/>')}</button>
        </span>
        <span class="bgie-group bgie-colors">${COLORS.map(([c, n]) => `<button data-color="${c}" title="${n}"><i style="background:${c}"></i></button>`).join("")}</span>
        <span class="bgie-group">
          <button data-size="-1" title="Thinner / smaller">${svg('<path d="M4 8h8"/>')}</button>
          <span class="bgie-size"></span>
          <button data-size="1" title="Thicker / bigger">${svg('<path d="M8 4v8M4 8h8"/>')}</button>
        </span>
        <span class="bgie-group">
          <button data-act="undo" title="Undo (⌘Z / Ctrl+Z)">${svg('<path d="M4 6.5h6a3 3 0 0 1 0 6H6.5"/><path d="M6.5 4L4 6.5 6.5 9"/>')}</button>
        </span>
        <span class="bgie-spacer"></span>
        <button class="bgie-btn" data-act="cancel" title="Close without saving (Esc)">Cancel</button>
        <button class="bgie-btn primary" data-act="save" title="Save and overwrite the image (⌘S / Ctrl+S)">Save</button>
      </div>
      <div class="bgie-stage"><div class="bgie-wrap"><canvas class="bgie-base"></canvas><canvas class="bgie-live"></canvas></div></div>`;
    document.body.appendChild(ui);
    ui.querySelector(".bgie-title").textContent = opts.title || "";
    const stage = ui.querySelector(".bgie-stage"), wrap = ui.querySelector(".bgie-wrap");
    const base = ui.querySelector(".bgie-base"), live = ui.querySelector(".bgie-live");
    const bctx = base.getContext("2d"), lctx = live.getContext("2d");
    let tool = "pen", color = COLORS[0][0], sizeStep = 2, history = [], dirty = false, scale = 1, textBox = null, saving = false;

    const img = new Image();
    img.onload = () => {
      base.width = live.width = img.naturalWidth; base.height = live.height = img.naturalHeight;
      bctx.fillStyle = "#fff"; bctx.fillRect(0, 0, base.width, base.height);
      bctx.drawImage(img, 0, 0);
      fit(); paintTools();
    };
    img.onerror = () => { alert("Could not load the image."); close(); };
    img.src = src + (src.includes("?") ? "&" : "?") + "edit=" + Date.now();

    function svg(d) {
      return `<svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round">${d}</svg>`;
    }
    function fit() {
      const r = stage.getBoundingClientRect();
      scale = Math.min(1, (r.width - 40) / base.width, (r.height - 40) / base.height);
      wrap.style.width = base.width * scale + "px"; wrap.style.height = base.height * scale + "px";
    }
    // sizes in image pixels, relative to the image so a snip and a big figure feel the same
    const unit = () => Math.max(base.width, base.height) / 600;
    const penW = () => [1, 1.6, 2.4, 3.6, 5.5][sizeStep] * unit();
    const hlW = () => [6, 9, 13, 18, 26][sizeStep] * unit();
    const fontPx = () => [9, 12, 16, 22, 30][sizeStep] * unit();
    function paintTools() {
      ui.querySelectorAll("[data-tool]").forEach((b) => b.classList.toggle("on", b.dataset.tool === tool));
      ui.querySelectorAll("[data-color]").forEach((b) => b.classList.toggle("on", b.dataset.color === color));
      ui.querySelector(".bgie-size").textContent = ["XS", "S", "M", "L", "XL"][sizeStep];
      live.style.cursor = tool === "text" ? "text" : "crosshair";
    }
    function snapshot() { history.push(bctx.getImageData(0, 0, base.width, base.height)); if (history.length > 30) history.shift(); }
    function undo() { commitText(); const s = history.pop(); if (s) { bctx.putImageData(s, 0, 0); dirty = history.length > 0; } }
    const pt = (e) => { const r = live.getBoundingClientRect(); return [(e.clientX - r.left) / scale, (e.clientY - r.top) / scale]; };

    // ---- pen / highlighter: draw the stroke on the live layer, then merge it once (no alpha build-up)
    let pts = null;
    live.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      if (tool === "text") { e.preventDefault(); commitText(); return startText(e); }
      live.setPointerCapture(e.pointerId); pts = [pt(e)]; drawLive();
    });
    live.addEventListener("pointermove", (e) => { if (pts) { pts.push(pt(e)); drawLive(); } });
    const end = () => {
      if (!pts) return;
      snapshot();
      bctx.save();
      if (tool === "hl") { bctx.globalAlpha = 0.45; bctx.globalCompositeOperation = "multiply"; }
      bctx.drawImage(live, 0, 0); bctx.restore();
      lctx.clearRect(0, 0, live.width, live.height); pts = null; dirty = true;
    };
    live.addEventListener("pointerup", end); live.addEventListener("pointercancel", end);
    function drawLive() {
      lctx.clearRect(0, 0, live.width, live.height);
      lctx.lineCap = "round"; lctx.lineJoin = "round";
      lctx.strokeStyle = tool === "hl" ? HL_COLORS[color] : color;
      lctx.lineWidth = tool === "hl" ? hlW() : penW();
      if (tool === "hl") lctx.lineCap = "butt";
      lctx.beginPath(); lctx.moveTo(pts[0][0], pts[0][1]);
      if (pts.length === 1) lctx.lineTo(pts[0][0] + 0.01, pts[0][1]);
      for (let i = 1; i < pts.length; i++) lctx.lineTo(pts[i][0], pts[i][1]);
      // live preview of the highlighter at its final transparency
      live.style.opacity = tool === "hl" ? "0.45" : "1";
      lctx.stroke();
    }

    // ---- text: a box over the image; Enter (or clicking elsewhere) writes it into the image
    function startText(e) {
      const [x, y] = pt(e);
      textBox = document.createElement("textarea");
      textBox.className = "bgie-text"; textBox.rows = 1;
      Object.assign(textBox.style, { left: x * scale + "px", top: y * scale - fontPx() * scale * 0.6 + "px",
        fontSize: fontPx() * scale + "px", color });
      textBox.dataset.x = x; textBox.dataset.y = y;
      wrap.appendChild(textBox);
      const grow = () => { textBox.style.height = "auto"; textBox.style.height = textBox.scrollHeight + "px";
        textBox.style.width = "auto"; textBox.style.width = Math.max(40, textBox.scrollWidth + 4) + "px"; };
      textBox.addEventListener("input", grow);
      textBox.addEventListener("keydown", (ev) => {
        ev.stopPropagation();
        if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); commitText(); }
        if (ev.key === "Escape") { ev.preventDefault(); textBox.remove(); textBox = null; }
      });
      setTimeout(() => textBox && textBox.focus(), 0); grow();
    }
    function commitText() {
      if (!textBox) return;
      const t = textBox.value.replace(/\s+$/, ""), x = +textBox.dataset.x, y = +textBox.dataset.y;
      const c = textBox.style.color, fs = parseFloat(textBox.style.fontSize) / scale;
      textBox.remove(); textBox = null;
      if (!t) return;
      snapshot();
      bctx.save();
      bctx.font = `600 ${fs}px -apple-system, "Segoe UI", "Helvetica Neue", Arial, sans-serif`;
      bctx.fillStyle = c; bctx.textBaseline = "middle";
      bctx.lineJoin = "round"; bctx.strokeStyle = "rgba(255,255,255,.85)"; bctx.lineWidth = fs * 0.18;
      t.split("\n").forEach((line, i) => { const ly = y + i * fs * 1.25; bctx.strokeText(line, x, ly); bctx.fillText(line, x, ly); });
      bctx.restore(); dirty = true;
    }

    // ---- toolbar
    ui.querySelector(".bgie-bar").addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      if (b.dataset.tool) { commitText(); tool = b.dataset.tool; }
      if (b.dataset.color) { color = b.dataset.color; if (textBox) textBox.style.color = color; }
      if (b.dataset.size) sizeStep = Math.max(0, Math.min(4, sizeStep + +b.dataset.size));
      if (b.dataset.act === "undo") undo();
      if (b.dataset.act === "cancel") return cancel();
      if (b.dataset.act === "save") return save();
      paintTools();
    });
    function onKey(e) {
      if (textBox && document.activeElement === textBox) return;
      const mod = e.metaKey || e.ctrlKey;
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); cancel(); }
      else if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); }
      else if (mod && e.key.toLowerCase() === "s") { e.preventDefault(); save(); }
      else if (!mod && !e.altKey) {
        const k = e.key.toLowerCase(), t = { p: "pen", h: "hl", t: "text" }[k];
        if (t) { e.preventDefault(); tool = t; paintTools(); }
        else return;
      } else return;
      e.stopPropagation();
    }
    document.addEventListener("keydown", onKey, true);
    window.addEventListener("resize", fit);
    function close() { document.removeEventListener("keydown", onKey, true); window.removeEventListener("resize", fit); ui.remove(); }
    function cancel() {
      commitText();
      if (dirty && !confirm("Discard your marks on this image?")) return;
      close(); opts.onCancel && opts.onCancel();
    }
    async function save() {
      if (saving) return;
      commitText();
      if (!dirty) return close();
      saving = true; ui.querySelector('[data-act="save"]').textContent = "Saving…";
      try {
        const blob = await new Promise((res) => base.toBlob(res, type, 0.92));
        await opts.onSave(blob);
        close();
      } catch (err) {
        alert("Save failed: " + err.message);
        saving = false; ui.querySelector('[data-act="save"]').textContent = "Save";
      }
    }
  };
})();

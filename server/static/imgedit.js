// BibGallery image editor: pen, highlighter, box, ellipse and text on top of an image, then save (overwrite).
// Used by the gallery (✎ on an image) and the PDF reader (Snip & mark).
//   bgEditImage(src, { title, onSave: async (blob) => {...}, type: "image/jpeg" | "image/png" })
(function () {
  // shortcuts as this platform writes them: "Alt+S" -> ⌥S on a Mac; "Mod" is ⌘ on a Mac, Ctrl elsewhere
  const IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
  const kb = (s) => IS_MAC ? s.replace(/Mod\+/g, "⌘").replace(/Alt\+/g, "⌥").replace(/Shift\+/g, "⇧") : s.replace(/Mod\+/g, "Ctrl+");
  const COLORS = [["#d0121b", "Red"], ["#1f1d1a", "Black"], ["#1f5fbf", "Blue"], ["#1f8a3a", "Green"], ["#f2c200", "Yellow"]];
  const HL_COLORS = { "#d0121b": "#ff6b6b", "#1f1d1a": "#9a9a9a", "#1f5fbf": "#7fb2ff", "#1f8a3a": "#7ddc8f", "#f2c200": "#ffe14d" };

  const I = (name) => (window.BG_ICONS || {})[name] || name;  // shared icon set (/static/icons.js)

  window.bgEditImage = function (src, opts = {}) {
    const type = opts.type || (/\.png(\?|$)/i.test(src) ? "image/png" : "image/jpeg");
    const ui = document.createElement("div");
    ui.className = "bgie";
    ui.innerHTML = `
      <div class="bgie-bar">
        <span class="bgie-title"></span>
        <span class="bgie-group">
          <button data-tool="pen" title="Pen (P)">${I("edit")}</button>
          <button data-tool="hl" title="Highlighter (H)">${I("mark")}</button>
          <button data-tool="rect" title="Box (R): drag; hold Shift for a square">${I("rect")}</button>
          <button data-tool="ellipse" title="Ellipse (E): drag; hold Shift for a circle">${I("ellipse")}</button>
          <button data-tool="text" title="Text (T): click on the image, type, Enter">${I("text")}</button>
        </span>
        <span class="bgie-group bgie-colors">${COLORS.map(([c, n]) => `<button data-color="${c}" title="${n}"><i style="background:${c}"></i></button>`).join("")}</span>
        <span class="bgie-group">${[["Thin / small", 2], ["Medium", 3.5], ["Thick / big", 5.5]].map(([n, r], i) =>
          `<button data-sz="${i}" title="${n}"><svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><circle cx="8" cy="8" r="${r}" fill="currentColor"/></svg></button>`).join("")}
        </span>
        <span class="bgie-group">
          <button data-act="undo" title="Undo (${kb("Mod+Z")})">${I("undo")}</button>
        </span>
        <span class="bgie-group">
          <button data-zoom="-1" title="Zoom out (−, or the mouse wheel)">${I("minus")}</button>
          <button class="bgie-zoom" data-zoom="fit" title="Fit to the window (0)">100%</button>
          <button data-zoom="1" title="Zoom in (+, or the mouse wheel). Pan: hold Space and drag, or drag with the middle button">${I("plus")}</button>
        </span>
        <span class="bgie-spacer"></span>
        ${opts.onDelete ? `<button class="bgie-btn danger" data-act="delete" title="Delete this image (moved to Library/.trash, recoverable)">Delete</button>` : ""}
        <button class="bgie-btn" data-act="cancel" title="Close without saving (Esc)">Cancel</button>
        <button class="bgie-btn primary" data-act="save" title="Save and overwrite the image (${kb("Mod+S")})">Save</button>
      </div>
      <div class="bgie-stage"><div class="bgie-wrap"><canvas class="bgie-base"></canvas><canvas class="bgie-live"></canvas></div></div>`;
    document.body.appendChild(ui);
    ui.querySelector(".bgie-title").textContent = opts.title || "";
    const stage = ui.querySelector(".bgie-stage"), wrap = ui.querySelector(".bgie-wrap");
    const base = ui.querySelector(".bgie-base"), live = ui.querySelector(".bgie-live");
    const bctx = base.getContext("2d"), lctx = live.getContext("2d");
    let tool = "pen", color = COLORS[0][0], sizeStep = 1, history = [], dirty = false, scale = 1, textBox = null, saving = false;
    let fitMode = true;  // follow the window size until the user zooms

    const img = new Image();
    img.onload = () => {
      base.width = live.width = img.naturalWidth; base.height = live.height = img.naturalHeight;
      bctx.fillStyle = "#fff"; bctx.fillRect(0, 0, base.width, base.height);
      bctx.drawImage(img, 0, 0);
      fit(); paintTools();
    };
    img.onerror = () => { alert("Could not load the image (if it is in Box online-only, it may still be downloading: try again)."); close(); };
    const loading = document.createElement("div"); loading.className = "bgie-loading"; loading.textContent = "Loading…";
    stage.appendChild(loading);
    img.addEventListener("load", () => loading.remove());
    img.src = src + (src.includes("?") ? "&" : "?") + "edit=" + Date.now();

    const fitScale = () => { const r = stage.getBoundingClientRect(); return Math.min(1, (r.width - 40) / base.width, (r.height - 40) / base.height); };
    function setScale(s, cx, cy) {  // zoom keeping the image point under (cx, cy) in place (default: the stage centre)
      commitText();
      const lo = Math.min(fitScale(), 0.1), hi = 8;
      s = Math.max(lo, Math.min(hi, s));
      const sr = stage.getBoundingClientRect(), before = wrap.getBoundingClientRect();
      if (cx == null) { cx = sr.left + sr.width / 2; cy = sr.top + sr.height / 2; }
      const px = (cx - before.left) / scale, py = (cy - before.top) / scale;
      scale = s;
      wrap.style.width = base.width * scale + "px"; wrap.style.height = base.height * scale + "px";
      const after = wrap.getBoundingClientRect();
      stage.scrollLeft += after.left + px * scale - cx;
      stage.scrollTop += after.top + py * scale - cy;
      ui.querySelector(".bgie-zoom").textContent = Math.round(scale * 100) + "%";
      live.style.cursor = brushCursor();  // the brush dot follows the zoom
    }
    function fit() { fitMode = true; setScale(fitScale()); }
    function zoomBy(f, cx, cy) { fitMode = false; setScale(scale * f, cx, cy); }
    // mouse wheel: zoom around the pointer (a trackpad pinch arrives as a wheel with Ctrl, same thing)
    stage.addEventListener("wheel", (e) => {
      e.preventDefault();
      const step = Math.max(-1, Math.min(1, -e.deltaY / (e.deltaMode === 1 ? 3 : 100)));
      if (step) zoomBy(Math.pow(1.25, step), e.clientX, e.clientY);
    }, { passive: false });
    // pan: hold Space and drag, or drag with the middle button
    let spaceDown = false, pan = null, panned = false;
    stage.addEventListener("pointerdown", (e) => {
      if (!(e.button === 1 || (e.button === 0 && spaceDown))) return;
      e.preventDefault(); e.stopPropagation();
      pan = { x: e.clientX, y: e.clientY, l: stage.scrollLeft, t: stage.scrollTop }; panned = true;
      stage.setPointerCapture(e.pointerId); stage.classList.add("panning");
    }, true);
    stage.addEventListener("pointermove", (e) => {
      if (!pan) return;
      stage.scrollLeft = pan.l - (e.clientX - pan.x); stage.scrollTop = pan.t - (e.clientY - pan.y);
    });
    const endPan = () => { pan = null; stage.classList.remove("panning"); };
    stage.addEventListener("pointerup", endPan); stage.addEventListener("pointercancel", endPan);
    // sizes in image pixels, relative to the image so a snip and a big figure feel the same
    const unit = () => Math.max(base.width, base.height) / 600;
    const penW = () => [1.4, 2.4, 4.5][sizeStep] * unit();   // three sizes: thin, medium, thick
    const hlW = () => [8, 13, 22][sizeStep] * unit();
    const fontPx = () => [11, 16, 24][sizeStep] * unit();
    // cursor = the brush: a dot in the current colour at the stroke's real on-screen width
    // (the highlighter's dot is see-through like its ink); text keeps the text cursor
    function brushCursor() {
      if (tool === "text") return "text";
      const hl = tool === "hl";
      const d = Math.max(4, Math.min(120, (hl ? hlW() : penW()) * scale));
      const box = Math.ceil(d + 4), c = box / 2;
      const ink = hl ? HL_COLORS[color] : color;
      const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${box}" height="${box}" viewBox="0 0 ${box} ${box}">`
        + `<circle cx="${c}" cy="${c}" r="${d / 2 + 0.75}" fill="none" stroke="rgba(255,255,255,.95)" stroke-width="1.5"/>`
        + `<circle cx="${c}" cy="${c}" r="${d / 2}" fill="${ink}" fill-opacity="${hl ? 0.55 : 1}" stroke="rgba(0,0,0,.35)" stroke-width=".75"/></svg>`;
      return `url("data:image/svg+xml,${encodeURIComponent(svg)}") ${Math.round(c)} ${Math.round(c)}, crosshair`;
    }
    function paintTools() {
      ui.querySelectorAll("[data-tool]").forEach((b) => b.classList.toggle("on", b.dataset.tool === tool));
      ui.querySelectorAll("[data-color]").forEach((b) => b.classList.toggle("on", b.dataset.color === color));
      ui.querySelectorAll("[data-sz]").forEach((b) => b.classList.toggle("on", +b.dataset.sz === sizeStep));
      live.style.cursor = brushCursor();
    }
    function snapshot() { history.push(bctx.getImageData(0, 0, base.width, base.height)); if (history.length > 30) history.shift(); }
    function undo() { commitText(); const s = history.pop(); if (s) { bctx.putImageData(s, 0, 0); dirty = history.length > 0; } }
    const pt = (e) => { const r = live.getBoundingClientRect(); return [(e.clientX - r.left) / scale, (e.clientY - r.top) / scale]; };

    // ---- pen / highlighter / box / ellipse: draw on the live layer, then merge it once (no alpha build-up)
    let pts = null, shift = false;
    const isShape = () => tool === "rect" || tool === "ellipse";
    live.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      if (tool === "text") { e.preventDefault(); commitText(); return startText(e); }
      live.setPointerCapture(e.pointerId); pts = [pt(e)]; shift = e.shiftKey; drawLive();
    });
    live.addEventListener("pointermove", (e) => {
      if (!pts) return;
      shift = e.shiftKey;
      if (isShape()) pts[1] = pt(e); else pts.push(pt(e));
      drawLive();
    });
    const end = () => {
      if (!pts) return;
      if (isShape() && (!pts[1] || Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) < 3 * unit())) {
        lctx.clearRect(0, 0, live.width, live.height); pts = null; return;  // a click, not a drag
      }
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
      live.style.opacity = tool === "hl" ? "0.45" : "1";
      if (isShape()) {
        if (!pts[1]) return;
        const [x0, y0] = pts[0];
        let w = pts[1][0] - x0, h = pts[1][1] - y0;
        if (shift) { const m = Math.max(Math.abs(w), Math.abs(h)); w = Math.sign(w || 1) * m; h = Math.sign(h || 1) * m; }
        lctx.beginPath();
        if (tool === "rect") lctx.rect(x0, y0, w, h);
        else lctx.ellipse(x0 + w / 2, y0 + h / 2, Math.abs(w) / 2, Math.abs(h) / 2, 0, 0, 2 * Math.PI);
        lctx.stroke();
        return;
      }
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
      if (b.dataset.sz) sizeStep = +b.dataset.sz;
      if (b.dataset.zoom) { if (b.dataset.zoom === "fit") fit(); else zoomBy(b.dataset.zoom === "1" ? 1.25 : 0.8); return; }
      if (b.dataset.act === "undo") undo();
      if (b.dataset.act === "cancel") return cancel();
      if (b.dataset.act === "delete") return del();
      if (b.dataset.act === "save") return save();
      paintTools();
    });
    function onKey(e) {
      if (textBox && document.activeElement === textBox) return;
      const mod = e.metaKey || e.ctrlKey;
      if (e.code === "Space" && !mod) { e.preventDefault(); e.stopPropagation(); if (!spaceDown) { spaceDown = true; stage.classList.add("can-pan"); } return; }
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); cancel(); }
      else if (!mod && (e.key === "+" || e.key === "=")) { e.preventDefault(); zoomBy(1.25); }
      else if (!mod && (e.key === "-" || e.key === "_")) { e.preventDefault(); zoomBy(0.8); }
      else if (!mod && e.key === "0") { e.preventDefault(); fit(); }
      else if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); }
      else if (mod && e.key.toLowerCase() === "s") { e.preventDefault(); save(); }
      else if (!mod && !e.altKey) {
        const k = e.key.toLowerCase(), t = { p: "pen", h: "hl", r: "rect", e: "ellipse", t: "text" }[k];
        if (t) { e.preventDefault(); tool = t; paintTools(); }
        else return;
      } else return;
      e.stopPropagation();
    }
    // click the dark area around the image to close (asks first if there are unsaved marks); only a click
    // that starts there too: a stroke that ends outside the image must not close the editor
    let downOnStage = false;
    stage.addEventListener("pointerdown", (e) => { downOnStage = e.target === stage; if (!pan) panned = false; });
    stage.addEventListener("click", (e) => { if (e.target === stage && downOnStage && !panned) cancel(); downOnStage = false; });
    const onKeyUp = (e) => { if (e.code === "Space") { spaceDown = false; stage.classList.remove("can-pan"); } };
    const onResize = () => { if (fitMode) fit(); };
    document.addEventListener("keydown", onKey, true);
    document.addEventListener("keyup", onKeyUp, true);
    window.addEventListener("resize", onResize);
    function close() {
      document.removeEventListener("keydown", onKey, true); document.removeEventListener("keyup", onKeyUp, true);
      window.removeEventListener("resize", onResize); ui.remove();
    }
    function cancel() {
      commitText();
      if (dirty && !confirm("Discard your marks on this image?")) return;
      close(); opts.onCancel && opts.onCancel();
    }
    async function del() {
      commitText();
      if (!confirm(`Delete this image?\n${opts.title || ""}\n(moved to Library/.trash, recoverable)`)) return;
      try { await opts.onDelete(); close(); } catch (err) { alert("Delete failed: " + err.message); }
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

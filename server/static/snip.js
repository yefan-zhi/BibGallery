// Injected into the PDF.js viewer: region screenshot -> re-rendered at high DPI -> saved next to the PDF.
const DPI = 200;
const app = window.PDFViewerApplication;
// shortcuts as this platform writes them: "Alt+S" -> ⌥S on a Mac; "Mod" is ⌘ on a Mac, Ctrl elsewhere
const IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
const kb = (s) => IS_MAC ? s.replace(/Mod\+/g, "⌘").replace(/Alt\+/g, "⌥").replace(/Shift\+/g, "⇧") : s.replace(/Mod\+/g, "Ctrl+");
const fileParam = new URLSearchParams(location.search).get("file") || "";
const REL = decodeURIComponent(fileParam).replace(/^\/files\//, ""); // "<Category>/<file>.pdf"

function toast(msg, ms = 3000) {
  let stack = document.getElementById("bg-toasts");
  if (!stack) { stack = document.createElement("div"); stack.id = "bg-toasts"; document.body.appendChild(stack); }
  const t = document.createElement("div"); t.className = "bg-toast"; t.innerHTML = msg;
  stack.appendChild(t); setTimeout(() => t.remove(), ms);
  return t;
}

const ICON = (name) => (window.BG_ICONS || {})[name] || "";
const label = (el, icon, text) => { el.innerHTML = ICON(icon) + `<span>${text}</span>`; };
const btn = document.createElement("button");
// bottom right: icon-only round buttons in one row (Take note, Snip)
const actions = document.createElement("div"); actions.id = "bg-actions";
document.body.appendChild(actions);
btn.id = "bg-snip"; btn.className = "bg-round"; btn.innerHTML = ICON("scissors"); btn.title = `Snip: screenshot a region into the library (${kb("Alt+S")})`;
actions.appendChild(btn);

// ---- star: hollow / solid star in front of the floating key (like the gallery cards)
let entryKey = null, starred = false, starBtn = null;
function paintStar() {
  if (!starBtn) return;
  starBtn.textContent = starred ? "★" : "☆";
  starBtn.classList.toggle("on", starred);
  starBtn.title = (starred ? "Unstar " : "Star ") + entryKey + ` (${kb("Alt+D")})`;
}
(async () => {
  try {
    const r = await (await fetch("/api/resolve-file?path=" + encodeURIComponent(REL))).json();
    if (!r.key) return;
    entryKey = r.key;
    showKey(entryKey);
    try {  // opening an entry's PDF counts as using it (see markRecent in gallery.js)
      const list = JSON.parse(localStorage.getItem("bg-recent") || "[]").filter((k) => k !== entryKey);
      localStorage.setItem("bg-recent", JSON.stringify([entryKey, ...list].slice(0, 20)));
    } catch {}
    starred = !!(await (await fetch("/api/entry?key=" + encodeURIComponent(entryKey))).json()).star;
    paintStar(); noteBtn.style.display = "";
  } catch (e) { console.warn(e); }
})();
// floating citation key; click to copy
function showKey(key) {
  const box = document.createElement("div"); box.id = "bg-key";
  starBtn = document.createElement("button"); starBtn.className = "bg-keystar";
  starBtn.addEventListener("click", toggleStar);
  const el = document.createElement("span"); el.className = "bg-keytext";
  el.textContent = key; el.title = "Click to copy the citation key";
  box.append(starBtn, el);
  // gallery button first (leftmost), then the key pill; copy / edit / folder: round buttons of the same height, to its right
  const bar = document.createElement("div"); bar.id = "bg-keybar";
  bar.append(galBtn, box, copyBtn, editBtn, folderBtn);
  el.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(key); } catch {
      const t = document.createElement("textarea"); t.value = key; document.body.appendChild(t); t.select(); document.execCommand("copy"); t.remove();
    }
    toast("Copied <b>" + key + "</b>");
  });
  document.body.appendChild(bar);
}
async function toggleStar() {
  if (!entryKey) return;
  const resp = await fetch("/api/entry/star", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: entryKey, star: !starred }) });
  const j = await resp.json();
  if (!resp.ok) return toast("Star failed: " + j.error, 5000);
  starred = j.star; paintStar(); toast(starred ? "★ Starred " + entryKey : "☆ Unstarred " + entryKey);
}

let overlay = null;
function startSnip() {
  if (overlay) return stopSnip();
  overlay = document.createElement("div"); overlay.id = "bg-overlay";
  const box = document.createElement("div"); box.id = "bg-box"; overlay.appendChild(box);
  document.body.appendChild(overlay);
  btn.classList.add("on");
  let x0, y0, dragging = false;
  overlay.addEventListener("mousedown", (e) => { dragging = true; x0 = e.clientX; y0 = e.clientY; Object.assign(box.style, { left: x0 + "px", top: y0 + "px", width: 0, height: 0, display: "block" }); });
  overlay.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    Object.assign(box.style, { left: Math.min(x0, e.clientX) + "px", top: Math.min(y0, e.clientY) + "px", width: Math.abs(e.clientX - x0) + "px", height: Math.abs(e.clientY - y0) + "px" });
  });
  overlay.addEventListener("mouseup", async (e) => {
    dragging = false;
    const sel = { left: Math.min(x0, e.clientX), top: Math.min(y0, e.clientY), right: Math.max(x0, e.clientX), bottom: Math.max(y0, e.clientY) };
    stopSnip();
    if (sel.right - sel.left < 8 || sel.bottom - sel.top < 8) return;
    try { await capture(sel); } catch (err) { toast("Snip failed: " + err.message, 6000); console.error(err); }
  });
}
function stopSnip() { overlay?.remove(); overlay = null; btn.classList.remove("on"); }

function pageAt(sel) {
  const cx = (sel.left + sel.right) / 2, cy = (sel.top + sel.bottom) / 2;
  let best = null, bestArea = 0;
  for (const el of document.querySelectorAll("#viewer .page")) {
    const r = el.getBoundingClientRect();
    const w = Math.min(r.right, sel.right) - Math.max(r.left, sel.left);
    const h = Math.min(r.bottom, sel.bottom) - Math.max(r.top, sel.top);
    const area = w > 0 && h > 0 ? w * h : 0;
    if (area > bestArea || (!best && cx >= r.left && cx <= r.right && cy >= r.top && cy <= r.bottom)) { best = el; bestArea = area; }
  }
  return best;
}

async function capture(sel) {
  const pageEl = pageAt(sel);
  if (!pageEl) throw new Error("select inside a page");
  const n = +pageEl.dataset.pageNumber;
  const r = pageEl.getBoundingClientRect();
  const fx0 = Math.max(0, (sel.left - r.left) / r.width), fy0 = Math.max(0, (sel.top - r.top) / r.height);
  const fx1 = Math.min(1, (sel.right - r.left) / r.width), fy1 = Math.min(1, (sel.bottom - r.top) / r.height);
  const page = await app.pdfDocument.getPage(n);
  const viewport = page.getViewport({ scale: DPI / 72, rotation: (page.rotate + (app.pdfViewer.pagesRotation || 0)) % 360 });
  const x = Math.round(fx0 * viewport.width), y = Math.round(fy0 * viewport.height);
  const w = Math.round((fx1 - fx0) * viewport.width), h = Math.round((fy1 - fy0) * viewport.height);
  const canvas = document.createElement("canvas"); canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
  await page.render({ canvasContext: ctx, viewport, transform: [1, 0, 0, 1, -x, -y], background: "#fff" }).promise;
  const blob = await new Promise((res) => canvas.toBlob(res, "image/jpeg", 0.92));
  const resp = await fetch(`/api/snapshot?pdf=${encodeURIComponent(REL)}&ext=.jpg`, { method: "POST", body: blob });
  const j = await resp.json();
  if (!resp.ok) throw new Error(j.error);
  loadStrip();
  // the "Saved" message offers Edit image: open the snip in the mark-up editor (saving overwrites it)
  // and Copy: the snip as a PNG on the clipboard, to paste into a document or a chat
  const t = toast(`<span title="${esc(j.file)} (${w}×${h})">Snip saved · page ${n}</span>`
    + `<button class="bg-toastbtn" data-act="copy">${ICON("copy")}<span>Copy</span></button>`
    + `<button class="bg-toastbtn" data-act="edit">${ICON("edit")}<span>Edit image</span></button>`, 8000);
  t.querySelector('[data-act="copy"]').onclick = async () => {
    try {
      // the PNG is made inside the click (a promise in the ClipboardItem), so the browser still counts it as the user's
      const png = new Promise((res) => canvas.toBlob(res, "image/png"));
      await navigator.clipboard.write([new ClipboardItem({ "image/png": png })]);
      t.remove(); toast("Snip copied to the clipboard");
    } catch (err) { toast("Copy failed: " + esc(err.message), 6000); }
  };
  t.querySelector('[data-act="edit"]').onclick = () => {
    t.remove();
    const key = j.entry?.key || entryKey, cat = REL.split("/")[0];
    window.bgEditImage(`/files/${encodeURIComponent(cat)}/${encodeURIComponent(j.file)}`, {
      title: `${j.file} (page ${n})`, type: "image/jpeg",
      onSave: async (edited) => {
        const r = await fetch(`/api/entry/replace-image?key=${encodeURIComponent(key)}&file=${encodeURIComponent(j.file)}`, { method: "POST", body: edited });
        const k = await r.json(); if (!r.ok) throw new Error(k.error);
        toast(`Saved <b>${esc(j.file)}</b> with your marks`);
        loadStrip();
      },
      onDelete: async () => {  // a snip not worth keeping: gone straight from the editor
        await jpost("/api/entry/remove-file", { key, file: j.file });
        toast("Image deleted");
        await loadStrip();
      },
    });
  };
}

btn.addEventListener("click", () => startSnip());
window.addEventListener("keydown", (e) => {
  if (e.altKey && e.code === "KeyS") { e.preventDefault(); startSnip(); }
  if (e.altKey && e.code === "KeyN") { e.preventDefault(); toggleNotes(); }
  if (e.key === "Escape" && notePanel) { closeNotes(); }
  if (e.altKey && e.code === "KeyD") { e.preventDefault(); toggleStar(); }
  if (e.altKey && e.code === "KeyE") { e.preventDefault(); toggleEdit(); }
  if (e.altKey && e.code === "KeyC") { e.preventDefault(); copyBib(e.shiftKey); }
  if (e.altKey && e.code === "KeyG") { e.preventDefault(); goGallery(); }
  if (e.key === "Escape" && editPanel) { closeEdit(); }
  if (e.key === "Escape" && overlay) stopSnip();
}, true);

// ---- metadata editor (side panel)
const editBtn = document.createElement("button");
editBtn.className = "bg-keybtn"; editBtn.innerHTML = ICON("edit"); editBtn.title = `Edit metadata (${kb("Alt+E")})`;
editBtn.addEventListener("click", () => toggleEdit());
let editPanel = null;
const esc = (x) => String(x ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const jget = async (u) => { const r = await fetch(u); const j = await r.json(); if (!r.ok) throw new Error(j.error); return j; };
const jpost = async (u, b) => {
  const r = await fetch(u, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });
  const j = await r.json(); if (!r.ok) throw new Error(j.error); return j;
};
function splitKey(k) { const m = k.match(/^(.*?)-(\d{4})-(.*?)(-\d+)?$/); return m ? { author: m[1], year: m[2], theme: m[3] } : { author: "", year: "", theme: "" }; }
const setKeyIn = (bib, k) => bib.replace(/(@\w+\s*\{\s*)([^,\s]+)(\s*,)/, `$1${k}$3`);
function closeEdit(force) {
  if (!editPanel) return;
  if (!force && editPanel.isDirty?.() && !confirm("Discard unsaved changes?")) return;
  editPanel.remove(); editPanel = null; editBtn.classList.remove("on");
}
// The same editor as Edit in the gallery (gallery.js editEntry), as a side panel: same fields, same order
async function toggleEdit() {
  if (notePanel) closeNotes();
  if (editPanel) return closeEdit();
  if (!entryKey) return;
  const key = entryKey;
  const [v, cats] = await Promise.all([jget("/api/entry?key=" + encodeURIComponent(key)), jget("/api/categories")]);
  const p = splitKey(key);
  // attachments: notes (white cards) before images; drag within each group, × removes at once
  const attachHtml = (v) => [
    ...(v.notes || []).map((n, i) => `<div class="bg-mnote" data-note="${i}" draggable="true" title="${esc(n)}"><span>${esc(n)}</span><button data-rmnote="${i}" title="Delete this note">×</button></div>`),
    ...v.images.map((f) => `<div data-file="${esc(f)}" draggable="true"><img src="/files/${encodeURIComponent(v.category)}/${encodeURIComponent(f)}?v=${(v.image_ver || {})[f] || ""}"><button data-rm="${esc(f)}" title="Delete this image">×</button></div>`),
  ].join("") || "<small>none</small>";
  editPanel = document.createElement("div");
  editPanel.id = "bg-panel";
  editPanel.innerHTML = `
    <div class="bg-head"><b>Edit ${esc(key)}</b><button class="bg-x" title="Close (Esc)">×</button></div>
    <label>Category</label><select id="bg-cat">${cats.map((c) => `<option${c.name === v.category ? " selected" : ""} data-note="${c.entries} ${c.entries === 1 ? "entry" : "entries"}">${esc(c.name)}</option>`).join("")}</select>
    <div class="bg-row">
      <div><label>Author (key)</label><input id="bg-a" value="${esc(p.author)}"></div>
      <div class="bg-yr"><label>Year</label><input id="bg-y" value="${esc(p.year)}"></div>
      <div><label>Theme</label><input id="bg-t" list="bg-themes" value="${esc(p.theme)}"><datalist id="bg-themes"></datalist></div>
    </div>
    <label>New key: <b id="bg-newkey">${esc(key)}</b> &nbsp; <small>(changing the key or category renames / moves the PDF and images)</small></label>
    <label>BibTeX</label><textarea id="bg-bib" spellcheck="false">${esc(v.bibtex)}</textarea>
    <div class="bg-doirow"><input id="bg-doiin" placeholder="DOI or doi.org link" value="${esc(v.doi || "")}"><button id="bg-bydoi" title="Replace the BibTeX above with the DOI's record (Crossref / doi.org). Notes, images, PDF, star and theme stay; review and Save.">Replace BibTeX with DOI</button><button id="bg-publisher" title="Open the DOI's page (the publisher's) in a new tab">Publisher’s page ↗</button></div>
    <label>PDF</label><div class="bg-pdfrow"><span>${esc(v.pdf || "none")}</span>${v.pdf ? '<button id="bg-delpdf" title="Move this PDF to Library/.trash and unlink it (the entry stays)">Delete PDF</button>' : ""}</div>
    <label>Attachments <small>(notes, then images; drag to reorder)</small></label><div class="bg-thumbs" id="bg-thumbs">${attachHtml(v)}</div>
    <div class="bg-err" id="bg-err"></div>
    <div class="bg-btns">
      <button id="bg-doi" title="Add fields missing from this entry, looked up by DOI">Fill missing fields via DOI</button>
      <span style="flex:1"></span>
      <button id="bg-cancel">Cancel</button><button class="bg-primary" id="bg-save">Save</button>
    </div>`;
  document.body.appendChild(editPanel);
  editBtn.classList.add("on");
  const panel = editPanel, $p = (s) => panel.querySelector(s);
  const bib = $p("#bg-bib"), err = $p("#bg-err");
  const bibStart = bib.value;
  let order = null, dragEl = null, bibOrig = bib.value;
  panel.isDirty = () => bib.value !== bibStart || order != null;
  $p(".bg-x").onclick = () => closeEdit();
  $p("#bg-cancel").onclick = () => closeEdit();
  const loadThemes = async () => {
    const ts = await jget("/api/themes?category=" + encodeURIComponent($p("#bg-cat").value));
    $p("#bg-themes").innerHTML = ts.map((t) => `<option value="${esc(t.theme)}" label="${t.count} ${t.count === 1 ? "entry" : "entries"}">`).join("");
  };
  loadThemes();
  $p("#bg-cat").onchange = loadThemes;
  let tmr;
  const rekey = () => {
    clearTimeout(tmr);
    tmr = setTimeout(async () => {
      const a = $p("#bg-a").value, y = $p("#bg-y").value, t = $p("#bg-t").value;
      const same = a === p.author && y === p.year && t === p.theme;
      const k = same ? key : (await jget(`/api/suggest-key?author=${encodeURIComponent(a)}&year=${encodeURIComponent(y)}&theme=${encodeURIComponent(t)}&exclude=${encodeURIComponent(key)}`)).key;
      $p("#bg-newkey").textContent = k; bib.value = setKeyIn(bib.value, k);
    }, 250);
  };
  ["#bg-a", "#bg-y", "#bg-t"].forEach((s) => $p(s).addEventListener("input", rekey));
  bib.addEventListener("input", () => { const m = bib.value.match(/@\w+\s*\{\s*([^,\s]+)\s*,/); $p("#bg-newkey").textContent = m ? m[1] : "?"; });
  // keep pdf.js shortcuts from firing while typing
  panel.addEventListener("keydown", (e) => { if (e.key !== "Escape") e.stopPropagation(); });
  $p("#bg-doi").onclick = async () => {
    err.textContent = "";
    try {
      const r = await jpost("/api/entry/refresh", { key, bibtex: bib.value });
      const n = Object.keys(r.added).length;
      if (!n) return toast("Nothing missing");
      bib.value = r.bibtex; toast(`Added ${n} field(s): ${Object.keys(r.added).join(", ")}. Review and Save.`);
    } catch (e) { err.textContent = e.message; }
  };
  const byDoi = async () => {
    const b = $p("#bg-bydoi"), doi = $p("#bg-doiin").value.trim();
    if (!doi) return $p("#bg-doiin").focus();
    b.disabled = true; err.textContent = "";
    try {
      const r = await jpost("/api/entry/replace-doi", { bibtex: bib.value, doi });
      bib.value = r.bibtex;
      // the key follows the new record's first author and year (theme kept); shown above, applied on Save
      if (r.author_part && r.year && (r.author_part !== $p("#bg-a").value || r.year !== $p("#bg-y").value)) {
        $p("#bg-a").value = r.author_part; $p("#bg-y").value = r.year; rekey();
      }
      $p("#bg-save").classList.add("unsaved");
      toast(`BibTeX replaced from ${esc(r.source || "DOI")}: not saved yet. Review, then Save.`, 4000);
    } catch (e) { err.textContent = e.message; }
    b.disabled = false;
  };
  $p("#bg-bydoi").onclick = byDoi;
  {  // the publisher's page: the DOI in the box (as typed, or a doi.org link)
    const doiUrl = (d) => { d = String(d || "").trim().replace(/^(https?:\/\/)?(dx\.)?doi\.org\//i, "").replace(/^doi:\s*/i, "");
      return /^10\.\d{4,9}\//.test(d) ? "https://doi.org/" + d.split("/").map(encodeURIComponent).join("/") : ""; };
    const b = $p("#bg-publisher"), sync = () => { b.disabled = !doiUrl($p("#bg-doiin").value); };
    sync(); $p("#bg-doiin").addEventListener("input", sync);
    b.onclick = () => window.open(doiUrl($p("#bg-doiin").value), "_blank");
  }
  $p("#bg-doiin").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); byDoi(); } });
  $p("#bg-delpdf")?.addEventListener("click", async () => {
    if (!confirm(`Delete the PDF of ${key}?\n${v.pdf}\n\nIt moves to Library/.trash (recoverable). The entry, its BibTeX and images stay.`)) return;
    try {
      await jpost("/api/entry/remove-file", { key, file: v.pdf });
      location.replace("/c/" + encodeURIComponent(v.category) + "#" + encodeURIComponent(v.theme));
    } catch (e) { err.textContent = e.message; }
  });
  // attachments: delete (at once) + reorder (saved with Save)
  const thumbsEl = $p("#bg-thumbs");
  const reload = async () => {  // after a delete: fresh list, and the BibTeX without the deleted item
    const fresh = await jget("/api/entry?key=" + encodeURIComponent(key));
    thumbsEl.innerHTML = attachHtml(fresh); order = null;
    if (bib.value === bibOrig) bib.value = bibOrig = fresh.bibtex;
    else err.textContent = "Deleted. Your unsaved BibTeX edits still list it: Cancel and reopen Edit to start from the saved entry.";
    loadStrip();
  };
  thumbsEl.addEventListener("click", async (e) => {
    const f = e.target.dataset?.rm, ni = e.target.dataset?.rmnote;
    try {
      if (f != null) {
        if (!confirm("Delete image " + f + "?\n(moved to Library/.trash, recoverable)")) return;
        await jpost("/api/entry/remove-file", { key, file: f }); await reload();
      } else if (ni != null) {
        const text = e.target.closest(".bg-mnote").querySelector("span").textContent;
        if (!confirm(`Delete this note?\n\n“${text.slice(0, 120)}”\n\nThis cannot be undone.`)) return;
        await jpost("/api/entry/note", { key, index: +ni, delete: true }); await reload();
      }
    } catch (x) { err.textContent = x.message; }
  });
  thumbsEl.addEventListener("dragstart", (e) => { dragEl = e.target.closest("[data-file], [data-note]"); });
  thumbsEl.addEventListener("dragover", (e) => {
    e.preventDefault(); const over = e.target.closest("[data-file], [data-note]");
    if (!dragEl || !over || over === dragEl || ("note" in over.dataset) !== ("note" in dragEl.dataset)) return;  // notes stay before images
    thumbsEl.insertBefore(dragEl, over.compareDocumentPosition(dragEl) & 4 ? over : over.nextSibling); order = true;
  });
  $p("#bg-save").onclick = async () => {
    err.textContent = "";
    try {
      let r = await jpost("/api/entry/update", { key, bibtex: bib.value, category: $p("#bg-cat").value });
      // files are named '<key> <Title>.pdf' and '<key> <Title> N.jpg': offer the renames when they no longer match
      const mv = r.renames || [];
      if (mv.length) {
        const list = mv.slice(0, 8).map((m) => `${m.from}\n   → ${m.to}${m.convert ? " (converted to JPEG)" : ""}`).join("\n")
          + (mv.length > 8 ? `\n… and ${mv.length - 8} more` : "");
        if (confirm(`Rename ${mv.length} file${mv.length === 1 ? "" : "s"} to match the entry?\n\n${list}`)) {
          try { r = await jpost("/api/entry/fix-names", { key: r.key }); }
          catch (e) { toast("Files not renamed: " + esc(e.message), 5000); }
        }
      }
      if (order) {  // after the update, so the new key / category is used and the BibTeX does not undo it
        const items = [...thumbsEl.querySelectorAll("[data-file], [data-note]")]
          .map((d) => "note" in d.dataset ? { note: +d.dataset.note } : { image: d.dataset.file });
        await jpost("/api/entry/arrange", { key: r.key, items });
      }
      const newRel = r.pdf ? r.category + "/" + r.pdf : null;
      if (newRel && newRel !== REL) {  // the PDF was renamed / moved: open it under its new name
        location.replace("/view/" + newRel.split("/").map(encodeURIComponent).join("/") + "#page=" + (app.page || 1));
        return;
      }
      entryKey = r.key;
      document.getElementById("bg-key").textContent = r.key;
      paintStar();
      closeEdit(true);
      toast("Saved <b>" + esc(r.key) + "</b>" + (r.category !== v.category ? ` · moved to ${esc(r.category)}` : ""));
      loadStrip();
    } catch (e) { err.textContent = e.message; }
  };
}

// ---- copy BibTeX
const copyBtn = document.createElement("button");
copyBtn.className = "bg-keybtn copy"; copyBtn.innerHTML = ICON("copy");
copyBtn.title = `Copy BibTeX (${kb("Alt+C")}). Shift-click: LaTeX-encoded`;
copyBtn.addEventListener("click", (e) => copyBib(e.shiftKey));
async function copyBib(latex) {
  if (!entryKey) return;
  try {
    const r = await fetch(`/api/entry/bibtex?key=${encodeURIComponent(entryKey)}${latex ? "&latex=1" : ""}`);
    if (!r.ok) throw new Error((await r.json()).error);
    const text = await r.text();
    try { await navigator.clipboard.writeText(text); }
    catch { const t = document.createElement("textarea"); t.value = text; document.body.appendChild(t); t.select(); document.execCommand("copy"); t.remove(); }
    toast(`Copied ${latex ? "LaTeX-encoded " : ""}BibTeX of <b>${entryKey}</b>`);
  } catch (e) { toast("Copy failed: " + e.message, 5000); }
}

// ---- jump to this entry in the gallery
const galBtn = document.createElement("button");
galBtn.className = "bg-keybtn"; galBtn.innerHTML = ICON("home");
galBtn.title = `Go to gallery: show this entry there (${kb("Alt+G")})`;
galBtn.addEventListener("click", () => goGallery());
function goGallery() {
  if (!entryKey) return;
  location.href = "/c/" + encodeURIComponent(REL.split("/")[0]) + "#entry=" + encodeURIComponent(entryKey);
}

// Quick tooltips for every button / control with a title (the browser's own appear late).
(function () {
  var tip = null, cur = null, timer = 0;
  function target(el) { return el && el.closest ? el.closest("button[title],button[data-tip],[data-tip]") : null; }  // buttons only
  function hide() { clearTimeout(timer); cur = null; if (tip) tip.style.opacity = "0"; }
  function show(el) {
    var text = el.dataset.tip;
    if (!text) return;
    if (!tip) { tip = document.createElement("div"); tip.className = "bg-tip"; document.body.appendChild(tip); }
    tip.textContent = text; tip.style.opacity = "0"; tip.style.display = "block";
    var r = el.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    var x = Math.min(Math.max(6, r.left + r.width / 2 - w / 2), innerWidth - w - 6);
    var y = r.top - h - 7; if (y < 6) y = r.bottom + 7;
    tip.style.left = x + "px"; tip.style.top = y + "px"; tip.style.opacity = "1";
  }
  document.addEventListener("pointerover", function (e) {
    var el = target(e.target);
    if (el === cur) return;
    hide();
    if (!el) return;
    if (el.hasAttribute("title")) { if (!el.dataset.tip) el.dataset.tip = el.getAttribute("title"); el.removeAttribute("title"); }
    if (el.disabled) return;
    cur = el; timer = setTimeout(function () { if (cur === el) show(el); }, 250);
  });
  document.addEventListener("pointerdown", hide, true);
  document.addEventListener("scroll", hide, true);
  window.addEventListener("blur", hide);
})();

// ---- notes (bib field `biji`), same notes as the cards in the gallery
const noteBtn = document.createElement("button");
noteBtn.id = "bg-note"; noteBtn.className = "bg-round"; noteBtn.innerHTML = ICON("note"); noteBtn.style.display = "none";
noteBtn.title = `Take note: write a note on this paper; it shows on its gallery card (${kb("Alt+N")})`;
actions.insertBefore(noteBtn, btn);
noteBtn.addEventListener("click", () => toggleNotes());
let notePanel = null;
function closeNotes() { notePanel?.remove(); notePanel = null; noteBtn.classList.remove("on"); }
function toggleNotes() { if (notePanel) return closeNotes(); openNotes(); }
async function openNotes() {
  if (!entryKey) return;
  if (editPanel) closeEdit();
  notePanel = document.createElement("div"); notePanel.id = "bg-panel"; notePanel.className = "bg-notes";
  document.body.appendChild(notePanel); noteBtn.classList.add("on");
  const post = async (body) => {
    const r = await fetch("/api/entry/note", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: entryKey, ...body }) });
    const j = await r.json(); if (!r.ok) throw new Error(j.error); loadStrip(); return j;
  };
  const render = (notes) => {
    notePanel.innerHTML = `
      <div class="bg-head"><b>Notes</b><button class="bg-x" title="Close (Esc)">×</button></div>
      <div class="bg-sub">${esc(entryKey)}</div>
      <div class="bg-notelist">${notes.length ? notes.map((n, i) => `<div class="bg-noteitem"><div>${esc(n)}</div><button class="bg-notedel" data-i="${i}" title="Delete this note">×</button></div>`).join("") : '<div class="bg-empty">No notes yet.</div>'}</div>
      <label>New note</label>
      <textarea id="bg-newnote" placeholder="Write a note… (${kb("Mod+Enter")} to save)"></textarea>
      <div class="bg-btns"><button id="bg-notesave" class="bg-primary">Save note</button></div>`;
    notePanel.querySelector(".bg-x").onclick = closeNotes;
    const ta = notePanel.querySelector("#bg-newnote"); setTimeout(() => ta.focus(), 30);
    const save = async () => {
      const t = ta.value.trim(); if (!t) return;
      try { const v = await post({ text: t }); toast("Note saved"); render(v.notes || []); } catch (e) { toast("Note failed: " + esc(e.message), 5000); }
    };
    notePanel.querySelector("#bg-notesave").onclick = save;
    ta.addEventListener("keydown", (e) => { e.stopPropagation(); if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) save(); if (e.key === "Escape") closeNotes(); });
    notePanel.querySelectorAll(".bg-notedel").forEach((b) => b.onclick = async () => {
      const preview = notes[+b.dataset.i].slice(0, 120);
      if (!confirm(`Delete this note?\n\n“${preview}”\n\nThis cannot be undone.`)) return;
      try { const v = await post({ index: +b.dataset.i, delete: true }); toast("Note deleted"); render(v.notes || []); } catch (e) { toast("Delete failed: " + esc(e.message), 5000); }
    });
  };
  try { render((await jget("/api/entry?key=" + encodeURIComponent(entryKey))).notes || []); }
  catch (e) { toast("Could not load notes: " + esc(e.message), 5000); closeNotes(); }
}

// ---- show the PDF in Finder / Explorer
const folderBtn = document.createElement("button");
folderBtn.className = "bg-keybtn"; folderBtn.innerHTML = ICON("folder");
folderBtn.title = "Show PDF in folder";
folderBtn.addEventListener("click", async () => {
  if (!entryKey) return;
  const r = await fetch("/api/entry/reveal", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: entryKey }) });
  if (!r.ok) toast("Could not show the PDF: " + esc((await r.json()).error), 5000);
});

// ---- select text in the PDF -> "Highlight" / "Add as note" (a note gets the selection, with PDF line breaks undone)
// PDF text comes as one line per printed line: join lines with spaces (no space between CJK
// characters), undo end-of-line hyphenation ("deforma-\ntion" -> "deformation"), keep blank-line
// paragraph breaks, expand ligatures (ﬁ -> fi) and drop soft hyphens.
function cleanPdfText(s) {
  const CJK = "\\u2e80-\\u9fff\\uac00-\\ud7af\\uf900-\\ufaff\\uff00-\\uffef\\u3000-\\u303f";
  let t = String(s || "").normalize("NFKC").replace(/\r\n?/g, "\n").replace(/[­​﻿]/g, "")
    .replace(/[  -   \t]/g, " ");
  return t.split(/\n[ ]*\n+/).map((para) => para
    .replace(/[ ]*\n[ ]*/g, "\n")
    .replace(/(\p{L})[-‐‑]\n(\p{Ll})/gu, "$1$2")               // hyphenated line break
    .replace(new RegExp(`([${CJK}])\\n(?=[${CJK}])`, "g"), "$1")         // CJK: no space
    .replace(/\n/g, " ").replace(/ {2,}/g, " ").trim()
  ).filter(Boolean).join("\n\n");
}
// Two buttons under a text selection: Highlight and Add as note. Neither clears the selection, so
// you can do both; each one turns into a check once done for this selection.
const selBar = document.createElement("div");
selBar.id = "bg-selbar"; selBar.style.display = "none";
selBar.innerHTML = `<button class="bg-selact" data-act="hl" title="Highlight the selected text (${kb("Alt+Shift+H")})">${ICON("mark")}<span>Highlight</span></button>`
  + `<button class="bg-selact" data-act="note" title="Add the selected text to this paper's notes (${kb("Alt+Shift+N")})">${ICON("note")}<span>Add as note</span></button>`;
document.body.appendChild(selBar);
const hlAct = selBar.querySelector('[data-act="hl"]'), noteAct = selBar.querySelector('[data-act="note"]');
function pdfSelection() {
  const sel = window.getSelection();
  if (!sel || sel.isCollapsed || !sel.rangeCount) return null;
  const r = sel.getRangeAt(0);
  const node = r.commonAncestorContainer.nodeType === 1 ? r.commonAncestorContainer : r.commonAncestorContainer.parentElement;
  if (!node || !node.closest("#viewer") || node.closest("#bg-panel")) return null;
  const text = cleanPdfText(sel.toString());
  if (!text) return null;
  const startEl = r.startContainer.nodeType === 1 ? r.startContainer : r.startContainer.parentElement;
  const pageEl = startEl?.closest(".page");
  return { text, range: r, page: pageEl ? +pageEl.dataset.pageNumber : null, inText: !!startEl?.closest(".textLayer") };
}
// what has been done for the current selection (same start and end = same selection)
let selDone = { id: null, hl: false, note: false };
const rangeId = (r) => [r.startContainer, r.startOffset, r.endContainer, r.endOffset];
const sameRange = (a, b) => !!a && !!b && a.every((x, i) => x === b[i]);
function markDone(btn, done, label) {
  btn.classList.toggle("done", done);
  btn.innerHTML = (done ? ICON("check") : ICON(btn === hlAct ? "mark" : "note")) + `<span>${label}</span>`;
}
function placeSelBtn() {
  const s = pdfSelection();
  if (!s) { selBar.style.display = "none"; return; }
  const id = rangeId(s.range);
  if (!sameRange(id, selDone.id)) selDone = { id, hl: false, note: false };
  hlAct.style.display = s.inText ? "" : "none";
  noteAct.style.display = entryKey ? "" : "none";
  if (!s.inText && !entryKey) { selBar.style.display = "none"; return; }
  markDone(hlAct, selDone.hl, selDone.hl ? "Highlighted" : "Highlight");
  markDone(noteAct, selDone.note, selDone.note ? "Note added" : "Add as note");
  const rects = [...s.range.getClientRects()].filter((x) => x.width > 0);
  const last = rects[rects.length - 1] || s.range.getBoundingClientRect();
  selBar.style.display = "";
  const w = selBar.offsetWidth, h = selBar.offsetHeight;
  let x = Math.min(Math.max(6, last.right - w / 2), innerWidth - w - 6), y = last.bottom + 8;
  if (y + h > innerHeight - 6) y = Math.max(6, last.top - h - 8);
  Object.assign(selBar.style, { left: x + "px", top: y + "px" });
}
let selTimer = 0;
document.addEventListener("selectionchange", () => { clearTimeout(selTimer); selTimer = setTimeout(placeSelBtn, 180); });
document.getElementById("viewerContainer")?.addEventListener("scroll", () => { if (selBar.style.display !== "none") placeSelBtn(); }, { passive: true });
selBar.addEventListener("mousedown", (e) => e.preventDefault());  // keep the selection
hlAct.addEventListener("click", () => highlightSelection());
noteAct.addEventListener("click", () => addSelectionNote());
window.addEventListener("keydown", (e) => {
  if (e.altKey && e.shiftKey && e.code === "KeyN") { e.preventDefault(); e.stopPropagation(); addSelectionNote(); }
  if (e.altKey && e.shiftKey && e.code === "KeyH") { e.preventDefault(); e.stopPropagation(); highlightSelection(); }
}, true);

// PDF.js annotation-editor mode: 0 = none, 9 = highlight. Resolves once the viewer is in mode m.
function editorMode(m) {
  return new Promise((resolve) => {
    if (app.pdfViewer?.annotationEditorMode === m) return resolve();
    const done = () => { app.eventBus.off("annotationeditormodechanged", on); clearTimeout(t); setTimeout(resolve, 0); };
    const on = (e) => { if (e.mode === m) done(); };
    const t = setTimeout(done, 2000);
    app.eventBus.on("annotationeditormodechanged", on);
    app.eventBus.dispatch("switchannotationeditormode", { source: window, mode: m });
  });
}
// PDF.js's own "highlight selection" (as in its context menu): a normal PDF.js highlight, saved by Save.
// Called in no-tool mode, PDF.js 4.10 switches to highlight mode and creates the highlight on the mode-changed
// event, but from the second time on its editor manager is still in no-tool mode then (updateMode awaits a
// settled promise first) and no highlight is made. So: highlight mode first, and wait until the manager is in
// it; put the selection back; highlight; back to no tool (where a mouse-up does not highlight again).
const uiManager = () => app.pdfViewer?._layerProperties?.annotationEditorUIManager;
async function managerIn(m) {
  for (let i = 0; i < 100; i++) {
    const u = uiManager();
    if (!u?.getMode || u.getMode() === m) return;
    await new Promise((r) => setTimeout(r, 20));
  }
}
let highlighting = false;
async function highlightSelection() {
  const s = pdfSelection();
  if (!s || !s.inText || highlighting) return;
  if (sameRange(rangeId(s.range), selDone.id) && selDone.hl) return;  // already highlighted
  highlighting = true;
  const range = s.range.cloneRange(), id = rangeId(s.range);
  const storage = app.pdfDocument?.annotationStorage, before = storage?.size ?? 0;
  try {
    await editorMode(9);
    await managerIn(9);
    const sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(range);
    app.eventBus.dispatch("editingaction", { source: window, name: "highlightSelection" });
    await editorMode(0);
    await managerIn(0);
    const ok = !storage || storage.size > before;
    if (ok) selDone = { ...selDone, id, hl: true };
    else toast("Could not highlight this selection: select it again and retry", 4000);
    const sel2 = window.getSelection(); sel2.removeAllRanges(); sel2.addRange(range);
    placeSelBtn();
  } finally { highlighting = false; }
}
async function addSelectionNote() {
  const s = pdfSelection();
  if (!s || !entryKey) return;
  if (sameRange(rangeId(s.range), selDone.id) && selDone.note) return;  // already added
  const text = s.text + (s.page ? ` (p. ${s.page})` : "");
  const id = rangeId(s.range);
  try {
    await jpost("/api/entry/note", { key: entryKey, text });
    if (sameRange(id, selDone.id)) { selDone.note = true; placeSelBtn(); }
    toast(`Note added${s.page ? " · page " + s.page : ""}: “${esc(s.text.length > 80 ? s.text.slice(0, 80) + "…" : s.text)}”`, 4000);
    if (notePanel) { closeNotes(); openNotes(); }
    loadStrip();
  } catch (e) { toast("Note failed: " + esc(e.message), 5000); }
}

// ---- carousel (bottom centre): this paper's notes and snips. Click one to enlarge it, click again
// (or Edit) to edit it: images open in the mark-up editor, notes become editable in place.
const strip = document.createElement("div");
strip.id = "bg-strip"; strip.style.display = "none";
strip.innerHTML = `<button class="bg-strip-nav" data-d="-1" title="Scroll left">‹</button><div class="bg-strip-track"></div>
  <button class="bg-strip-nav" data-d="1" title="Scroll right">›</button><button class="bg-strip-hide" title="Hide notes and snips">×</button>`;
const stripShow = document.createElement("button");
stripShow.id = "bg-strip-show"; stripShow.style.display = "none"; stripShow.title = "Show this paper's notes and snips";
document.body.append(strip, stripShow);
const track = strip.querySelector(".bg-strip-track");
let stripItems = [], stripHidden = false, stripEntry = null;
try { stripHidden = localStorage.getItem("bg-strip-hidden") === "1"; } catch {}
strip.querySelectorAll(".bg-strip-nav").forEach((b) => b.onclick = () => track.scrollBy({ left: +b.dataset.d * track.clientWidth * 0.8, behavior: "smooth" }));
strip.querySelector(".bg-strip-hide").onclick = () => setStripHidden(true);
stripShow.onclick = () => setStripHidden(false);
function setStripHidden(h) {
  stripHidden = h;
  try { localStorage.setItem("bg-strip-hidden", h ? "1" : "0"); } catch {}
  paintStrip();
}
const imgUrl = (v, f) => `/files/${encodeURIComponent(v.category)}/${encodeURIComponent(f)}?v=${(v.image_ver || {})[f] || Date.now()}`;
async function loadStrip() {
  if (!entryKey) return;
  try { stripEntry = await jget("/api/entry?key=" + encodeURIComponent(entryKey)); } catch (e) { console.warn(e); return; }
  const v = stripEntry;
  // attachments: notes (in their stored order) always before snips (in `file` order)
  stripItems = [...(v.notes || []).map((text, i) => ({ kind: "note", i, text })),
                ...(v.images || []).map((file) => ({ kind: "img", file, src: imgUrl(v, file) }))];
  track.innerHTML = stripItems.map((it, n) => it.kind === "note"
    ? `<button class="bg-strip-item note" draggable="true" data-n="${n}" title="Note ${it.i + 1}: click to enlarge, drag to reorder"><span>${esc(it.text)}</span></button>`
    : `<button class="bg-strip-item img" draggable="true" data-n="${n}" title="${esc(it.file)}: click to enlarge, drag to reorder"><img src="${esc(it.src)}" alt="" loading="lazy" draggable="false"></button>`).join("");
  track.querySelectorAll(".bg-strip-item").forEach((b) => b.onclick = () => openLight(+b.dataset.n));
  paintStrip();
  if (light) openLight(Math.min(light.n, stripItems.length - 1));
}
function paintStrip() {
  const has = stripItems.length > 0;
  strip.style.display = has && !stripHidden ? "" : "none";
  stripShow.style.display = has && stripHidden ? "" : "none";
  stripShow.innerHTML = ICON("gallery") + `<span>${stripItems.length}</span>`;
  layoutStrip();
  const over = track.scrollWidth > track.clientWidth + 2;
  strip.querySelectorAll(".bg-strip-nav").forEach((b) => b.style.visibility = over ? "visible" : "hidden");
}
// same row as the key bar (left) and the round buttons (right), bottom-aligned with them, centred
// in the gap between the two with equal space on both sides
const STRIP_GAP = 14;
function layoutStrip() {
  const kb = document.getElementById("bg-keybar")?.getBoundingClientRect();
  const ab = actions.getBoundingClientRect();
  const L = (kb && kb.width ? kb.right : 0) + STRIP_GAP, R = (ab.width ? ab.left : innerWidth) - STRIP_GAP;
  for (const el of [strip, stripShow]) {
    el.style.left = (L + R) / 2 + "px";
    el.style.maxWidth = Math.max(120, R - L) + "px";
  }
}
window.addEventListener("resize", paintStrip);
if (window.ResizeObserver) {
  const ro = new ResizeObserver(() => paintStrip());
  ro.observe(actions);
  const watchBar = setInterval(() => { const kb = document.getElementById("bg-keybar"); if (kb) { ro.observe(kb); clearInterval(watchBar); } }, 300);
  setTimeout(() => clearInterval(watchBar), 20000);
}
const waitKey = setInterval(() => { if (entryKey) { clearInterval(waitKey); loadStrip(); } }, 300);
setTimeout(() => clearInterval(waitKey), 20000);

// drag to reorder: notes among notes, snips among snips (notes always come first); saved on drop
let stripDrag = null;
track.addEventListener("dragstart", (e) => {
  const el = e.target.closest?.(".bg-strip-item");
  if (!el) return;
  stripDrag = { el, before: [...track.querySelectorAll(".bg-strip-item")].map((x) => x.dataset.n).join() };
  e.dataTransfer.effectAllowed = "move";
  e.dataTransfer.setData("text/x-bg-strip", el.dataset.n);
  setTimeout(() => el.classList.add("dragging"), 0);
});
track.addEventListener("dragover", (e) => {
  if (!stripDrag) return;
  const over = e.target.closest?.(".bg-strip-item");
  if (!over || over.classList.contains("note") !== stripDrag.el.classList.contains("note")) return;
  e.preventDefault();
  if (over === stripDrag.el) return;
  const r = over.getBoundingClientRect();
  track.insertBefore(stripDrag.el, e.clientX > r.left + r.width / 2 ? over.nextSibling : over);
  // scroll while dragging near an edge
  const tr = track.getBoundingClientRect();
  if (e.clientX < tr.left + 30) track.scrollLeft -= 12; else if (e.clientX > tr.right - 30) track.scrollLeft += 12;
});
track.addEventListener("drop", (e) => { if (stripDrag) e.preventDefault(); });
track.addEventListener("dragend", async () => {
  if (!stripDrag) return;
  const { el, before } = stripDrag;
  stripDrag = null;
  el.classList.remove("dragging");
  const now = [...track.querySelectorAll(".bg-strip-item")];
  if (now.map((x) => x.dataset.n).join() === before) return;
  try {
    const items = now.map((x) => stripItems[+x.dataset.n]).map((it) => it.kind === "note" ? { note: it.i } : { image: it.file });
    await jpost("/api/entry/arrange", { key: entryKey, items });
    toast("Reordered");
    if (notePanel) { closeNotes(); openNotes(); }
  } catch (err) { toast("Reorder failed: " + esc(err.message), 5000); }
  loadStrip();
});

// lightbox
let light = null;
function closeLight() { light?.el.remove(); light = null; }
function openLight(n) {
  if (n < 0 || n >= stripItems.length) return closeLight();
  closeLight();
  const it = stripItems[n];
  const el = document.createElement("div"); el.id = "bg-light";
  el.innerHTML = `<div class="bg-light-box ${it.kind}">
      <div class="bg-light-head"><b>${it.kind === "note" ? `Note ${it.i + 1} of ${stripEntry.notes.length}` : esc(it.file)}</b>
        <span style="flex:1"></span>
        <button class="bg-light-edit" title="${it.kind === "note" ? "Edit this note" : "Mark up this image: pen, highlighter, box, ellipse, text"}">${ICON("edit")}<span>Edit</span></button>
        <button class="bg-light-del" title="Delete">${ICON("trash")}</button>
        <button class="bg-x" title="Close (Esc)">×</button></div>
      <div class="bg-light-body">${it.kind === "note" ? `<div class="bg-light-note" title="Click to edit">${esc(it.text)}</div>`
        : `<img src="${esc(it.src)}" alt="" title="Click to edit">`}</div>
      <div class="bg-light-foot"><button class="bg-light-prev" title="Previous (←)"${n ? "" : " disabled"}>‹</button>
        <span>${n + 1} / ${stripItems.length}</span>
        <button class="bg-light-next" title="Next (→)"${n < stripItems.length - 1 ? "" : " disabled"}>›</button></div></div>`;
  document.body.appendChild(el);
  light = { el, n };
  const q = (s) => el.querySelector(s);
  el.addEventListener("click", (e) => { if (e.target === el) closeLight(); });
  q(".bg-x").onclick = closeLight;
  q(".bg-light-prev").onclick = () => openLight(n - 1);
  q(".bg-light-next").onclick = () => openLight(n + 1);
  const edit = () => it.kind === "note" ? editNoteInLight(it) : editImageFromLight(it);
  q(".bg-light-edit").onclick = edit;
  (q(".bg-light-note") || q(".bg-light-body img")).onclick = edit;
  q(".bg-light-del").onclick = () => deleteItem(it);
}
async function deleteItem(it, ask = true) {
  {
    const what = it.kind === "note" ? `this note?\n\n“${it.text.slice(0, 120)}”\n\nThis cannot be undone.` : `this image?\n${it.file}\n(moved to Library/.trash, recoverable)`;
    if (ask && !confirm("Delete " + what)) return false;
    try {
      if (it.kind === "note") await jpost("/api/entry/note", { key: entryKey, index: it.i, delete: true });
      else await jpost("/api/entry/remove-file", { key: entryKey, file: it.file });
      toast(it.kind === "note" ? "Note deleted" : "Image deleted");
      await loadStrip(); if (notePanel) { closeNotes(); openNotes(); }
      return true;
    } catch (e) { toast("Delete failed: " + esc(e.message), 5000); return false; }
  }
}
function editNoteInLight(it) {
  const body = light.el.querySelector(".bg-light-body");
  body.innerHTML = `<textarea class="bg-light-ta" spellcheck="true"></textarea>
    <div class="bg-btns"><button class="bg-danger bg-light-ndel">Delete</button><span style="flex:1"></span><button class="bg-light-cancel">Cancel</button><button class="bg-primary bg-light-save">Save (${kb("Mod+Enter")})</button></div>`;
  const ta = body.querySelector("textarea"); ta.value = it.text; setTimeout(() => ta.focus(), 20);
  light.editing = true;
  const save = async () => {
    const t = ta.value.trim();
    if (!t) return toast("The note is empty (use Delete to remove it)");
    try {
      await jpost("/api/entry/note", { key: entryKey, index: it.i, text: t });
      toast("Note saved"); light.editing = false;
      await loadStrip(); if (notePanel) { closeNotes(); openNotes(); }
    } catch (e) { toast("Save failed: " + esc(e.message), 5000); }
  };
  body.querySelector(".bg-light-save").onclick = save;
  body.querySelector(".bg-light-cancel").onclick = () => openLight(light.n);
  body.querySelector(".bg-light-ndel").onclick = async () => {
    const n = light.n;
    if (await deleteItem(it)) { light.editing = false; stripItems.length ? openLight(Math.min(n, stripItems.length - 1)) : closeLight(); }
  };
  ta.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) save();
    if (e.key === "Escape") openLight(light.n);
  });
}
function editImageFromLight(it) {
  const n = light.n; closeLight();
  window.bgEditImage(it.src.split("?")[0], {
    title: it.file, type: /\.png$/i.test(it.file) ? "image/png" : "image/jpeg",
    onSave: async (edited) => {
      const r = await fetch(`/api/entry/replace-image?key=${encodeURIComponent(entryKey)}&file=${encodeURIComponent(it.file)}`, { method: "POST", body: edited });
      const k = await r.json(); if (!r.ok) throw new Error(k.error);
      toast(`Saved <b>${esc(it.file)}</b> with your marks`);
      await loadStrip(); openLight(n);
    },
    onDelete: async () => { if (!(await deleteItem(it, false))) throw new Error("not deleted"); },
  });
}
window.addEventListener("keydown", (e) => {
  if (!light || light.editing || document.querySelector(".bgie")) return;
  if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeLight(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); e.stopPropagation(); openLight(light.n - 1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); e.stopPropagation(); openLight(light.n + 1); }
}, true);

// ---- Save (toolbar Save button, ⌘S / Ctrl+S) with annotations: overwrite the library's PDF in place,
// after asking. Without annotations Save downloads a copy, as PDF.js does.
let savingPdf = false;
const hasAnnotations = () => (app.pdfDocument?.annotationStorage.size || 0) > 0;
async function savePdfInPlace() {
  const doc = app.pdfDocument;
  if (!doc || savingPdf) return;
  const name = REL.split("/").pop();
  if (!confirm(`Overwrite this PDF in the library with your annotations?\n\n${name}\n\nThe previous version moves to Library/.trash (recoverable).`)) return;
  savingPdf = true;
  const box = app.appConfig?.appContainer?.classList; box?.add("wait");
  try {
    const data = await doc.saveDocument();
    const r = await fetch(`/api/pdf/save?pdf=${encodeURIComponent(REL)}`, { method: "POST", body: data });
    const j = await r.json(); if (!r.ok) throw new Error(j.error);
    doc.annotationStorage.resetModified();  // no "leave page?" warning any more
    toast(`Saved <b>${esc(name)}</b> with your annotations`);
  } catch (e) { toast("Save failed: " + esc(e.message), 6000); }
  finally { savingPdf = false; box?.remove("wait"); }
}
for (const id of ["downloadButton", "secondaryDownload"]) {
  document.getElementById(id)?.addEventListener("click", (e) => {
    if (!hasAnnotations()) return;
    e.preventDefault(); e.stopImmediatePropagation();
    if (id === "secondaryDownload") app.secondaryToolbar?.close();
    savePdfInPlace();
  }, true);
}
window.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && e.code === "KeyS" && hasAnnotations()) {
    e.preventDefault(); e.stopImmediatePropagation(); savePdfInPlace();
  }
}, true);

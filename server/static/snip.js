// Injected into the PDF.js viewer: region screenshot -> re-rendered at high DPI -> saved next to the PDF.
const DPI = 200;
const app = window.PDFViewerApplication;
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
btn.id = "bg-snip"; btn.className = "bg-round"; btn.innerHTML = ICON("scissors"); btn.title = "Snip: screenshot a region into the library (Alt+S)";
actions.appendChild(btn);

// ---- star: hollow / solid star in front of the floating key (like the gallery cards)
let entryKey = null, starred = false, starBtn = null;
function paintStar() {
  if (!starBtn) return;
  starBtn.textContent = starred ? "★" : "☆";
  starBtn.classList.toggle("on", starred);
  starBtn.title = (starred ? "Unstar " : "Star ") + entryKey + " (Alt+D)";
}
(async () => {
  try {
    const r = await (await fetch("/api/resolve-file?path=" + encodeURIComponent(REL))).json();
    if (!r.key) return;
    entryKey = r.key;
    showKey(entryKey);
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
  // copy / edit: round buttons of the same height, outside the key pill, to its right
  const bar = document.createElement("div"); bar.id = "bg-keybar";
  bar.append(box, copyBtn, editBtn, folderBtn, galBtn);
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
  // the "Saved" message offers Edit image: open the snip in the mark-up editor (saving overwrites it)
  const t = toast(`<span title="${esc(j.file)} (${w}×${h})">Snip saved · page ${n}</span><button class="bg-toastbtn">${ICON("edit")}<span>Edit image</span></button>`, 8000);
  t.querySelector(".bg-toastbtn").onclick = () => {
    t.remove();
    const key = j.entry?.key || entryKey, cat = REL.split("/")[0];
    window.bgEditImage(`/files/${encodeURIComponent(cat)}/${encodeURIComponent(j.file)}`, {
      title: `${j.file} (page ${n})`, type: "image/jpeg",
      onSave: async (edited) => {
        const r = await fetch(`/api/entry/replace-image?key=${encodeURIComponent(key)}&file=${encodeURIComponent(j.file)}`, { method: "POST", body: edited });
        const k = await r.json(); if (!r.ok) throw new Error(k.error);
        toast(`Saved <b>${esc(j.file)}</b> with your marks`);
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
editBtn.className = "bg-keybtn"; editBtn.innerHTML = ICON("edit"); editBtn.title = "Edit metadata (Alt+E)";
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
function closeEdit() { editPanel?.remove(); editPanel = null; editBtn.classList.remove("on"); }
async function toggleEdit() {
  if (notePanel) closeNotes();
  if (editPanel) return closeEdit();
  if (!entryKey) return;
  const key = entryKey;
  const [v, cats] = await Promise.all([jget("/api/entry?key=" + encodeURIComponent(key)), jget("/api/categories")]);
  const p = splitKey(key);
  editPanel = document.createElement("div");
  editPanel.id = "bg-panel";
  editPanel.innerHTML = `
    <div class="bg-head"><b>Edit metadata</b><button class="bg-x" title="Close (Esc)">×</button></div>
    <label>Category</label><select id="bg-cat">${cats.map((c) => `<option${c.name === v.category ? " selected" : ""}>${esc(c.name)}</option>`).join("")}</select>
    <div class="bg-row">
      <div><label>Author (key)</label><input id="bg-a" value="${esc(p.author)}"></div>
      <div><label>Year</label><input id="bg-y" value="${esc(p.year)}"></div>
    </div>
    <label>Theme</label><input id="bg-t" list="bg-themes" value="${esc(p.theme)}"><datalist id="bg-themes"></datalist>
    <label>Key</label><div id="bg-newkey">${esc(key)}</div>
    <label>BibTeX</label><textarea id="bg-bib" spellcheck="false">${esc(v.bibtex)}</textarea>
    <div class="bg-err" id="bg-err"></div>
    <div class="bg-btns"><button id="bg-doi" title="Add fields missing from this entry, looked up by DOI">Fill missing via DOI</button>
      <span style="flex:1"></span><button class="bg-primary" id="bg-save">Save</button></div>
    <div class="bg-danger"><span>PDF: ${esc(v.pdf || "none")}</span>
      <button id="bg-delpdf" title="Move this PDF to Library/.trash and unlink it (the entry stays)">Delete PDF</button></div>
    <div class="bg-hint">Changing author, year, theme or category renames / moves the PDF and its images.</div>`;
  document.body.appendChild(editPanel);
  editBtn.classList.add("on");
  const $p = (s) => editPanel.querySelector(s);
  const bib = $p("#bg-bib"), err = $p("#bg-err");
  $p(".bg-x").onclick = closeEdit;
  const loadThemes = async () => {
    const ts = await jget("/api/themes?category=" + encodeURIComponent($p("#bg-cat").value));
    $p("#bg-themes").innerHTML = ts.map((t) => `<option value="${esc(t.theme)}">`).join("");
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
  editPanel.addEventListener("keydown", (e) => { if (e.key !== "Escape") e.stopPropagation(); });
  $p("#bg-doi").onclick = async () => {
    err.textContent = "";
    try {
      const r = await jpost("/api/entry/refresh", { key, bibtex: bib.value });
      const n = Object.keys(r.added).length;
      if (!n) return toast("Nothing missing");
      bib.value = r.bibtex; toast(`Added ${Object.keys(r.added).join(", ")} — review and Save`);
    } catch (e) { err.textContent = e.message; }
  };
  $p("#bg-delpdf").onclick = async () => {
    if (!v.pdf) return;
    if (!confirm(`Delete the PDF of ${key}?\n${v.pdf}\n\nIt moves to Library/.trash (recoverable). The entry, its BibTeX and images stay.`)) return;
    try {
      await jpost("/api/entry/remove-file", { key, file: v.pdf });
      location.replace("/c/" + encodeURIComponent(v.category) + "#" + encodeURIComponent(v.theme));
    } catch (e) { err.textContent = e.message; }
  };
  $p("#bg-save").onclick = async () => {
    err.textContent = "";
    try {
      const r = await jpost("/api/entry/update", { key, bibtex: bib.value, category: $p("#bg-cat").value });
      const newRel = r.pdf ? r.category + "/" + r.pdf : null;
      if (newRel && newRel !== REL) {
        const page = app.page || 1;
        location.replace("/view/" + newRel.split("/").map(encodeURIComponent).join("/") + "#page=" + page);
        return;
      }
      entryKey = r.key;
      document.getElementById("bg-key").textContent = r.key;
      paintStar();
      closeEdit();
      toast("Saved <b>" + esc(r.key) + "</b>");
    } catch (e) { err.textContent = e.message; }
  };
}

// ---- copy BibTeX
const copyBtn = document.createElement("button");
copyBtn.className = "bg-keybtn"; copyBtn.innerHTML = ICON("copy");
copyBtn.title = "Copy BibTeX (Alt+C). Shift-click: LaTeX-encoded";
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
galBtn.title = "Go to gallery: show this entry there (Alt+G)";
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
noteBtn.title = "Take note: write a note on this paper; it shows on its gallery card (Alt+N)";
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
    const j = await r.json(); if (!r.ok) throw new Error(j.error); return j;
  };
  const render = (notes) => {
    notePanel.innerHTML = `
      <div class="bg-head"><b>Notes</b><button class="bg-x" title="Close (Esc)">×</button></div>
      <div class="bg-sub">${esc(entryKey)}</div>
      <div class="bg-notelist">${notes.length ? notes.map((n, i) => `<div class="bg-noteitem"><div>${esc(n)}</div><button class="bg-notedel" data-i="${i}" title="Delete this note">×</button></div>`).join("") : '<div class="bg-empty">No notes yet.</div>'}</div>
      <label>New note</label>
      <textarea id="bg-newnote" placeholder="Write a note… (⌘/Ctrl+Enter to save)"></textarea>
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

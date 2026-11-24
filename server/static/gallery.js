// BibGallery gallery page: live refresh + entry management (edit / move / attach / delete).
const $ = (s, el = document) => el.querySelector(s);
const CATEGORY = document.body.dataset.category;

async function api(path, opts = {}) {
  const r = await fetch("/api/" + path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
// Toasts stack bottom-right: the newest at the bottom, older ones pushed up until they expire.
function toast(msg, ms = 2500) {
  let stack = document.getElementById("toasts");
  if (!stack) { stack = document.createElement("div"); stack.id = "toasts"; document.body.appendChild(stack); }
  const t = document.createElement("div"); t.className = "toast"; t.textContent = msg;
  stack.appendChild(t); setTimeout(() => t.remove(), ms);
}
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---------------------------------------------------------------- live refresh
let refreshing = false;
async function refresh() {
  if (searchQ) return runSearch(searchQ);
  if (!CATEGORY || refreshing) return;
  refreshing = true;
  try {
    const main = $("main.content"), y = main.scrollTop;
    const f = await api("fragment?category=" + encodeURIComponent(CATEGORY));
    $("#themes").innerHTML = f.sidebar;
    main.innerHTML = f.content;
    window.bgSyncFilter?.();
    main.scrollTop = y;
  } catch (e) { console.warn(e); }
  refreshing = false;
}
function connect() {
  const es = new EventSource("/events");
  es.onopen = () => $("#live")?.classList.add("on");
  es.onerror = () => $("#live")?.classList.remove("on");
  es.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type !== "change") return;
    if (searchQ) { runSearch(searchQ); return; }
    if (CATEGORY) { if (m.categories.includes(CATEGORY)) { refresh(); toast("Updated"); } }
    else if (!document.querySelector(".modal-bg") && !IS_SEARCH) location.reload();
  };
}

// ---------------------------------------------------------------- live search
const IS_SEARCH = location.pathname === "/search";
let searchQ = "", searchTimer = null, searchSeq = 0, savedContent = null, savedSidebar = null;
async function runSearch(q) {
  const seq = ++searchSeq;
  const main = $("main.content");
  const r = await api("search-html?q=" + encodeURIComponent(q));
  if (seq !== searchSeq) return;  // a newer keystroke already answered
  main.innerHTML = r.html;
  main.scrollTop = 0;
  // sidebar lists the categories of the results (with counts), live
  const side = $("#themes"); if (side && r.sidebar != null) side.innerHTML = r.sidebar;
  window.bgSyncFilter?.();
}
const qbox = document.querySelector('.sidebar input[name=q]');
if (qbox) {
  if (IS_SEARCH) { qbox.value = new URLSearchParams(location.search).get("q") || ""; searchQ = qbox.value.trim(); }
  qbox.closest("form").addEventListener("submit", (e) => e.preventDefault());
  // × clear button (and Esc): empty the box and go back to the normal page
  const qclear = qbox.parentNode.querySelector(".qclear");
  const syncClear = () => { if (qclear) qclear.hidden = !qbox.value; };
  const clearSearch = () => { qbox.value = ""; syncClear(); qbox.dispatchEvent(new Event("input")); qbox.focus(); };
  qclear?.addEventListener("click", clearSearch);
  qbox.addEventListener("keydown", (e) => { if (e.key === "Escape" && qbox.value) { e.preventDefault(); clearSearch(); } });
  qbox.addEventListener("input", syncClear);
  syncClear();
  qbox.addEventListener("input", () => {
    clearTimeout(searchTimer);
    if (CATEGORY) return window.bgSetSearch?.(qbox.value.trim());  // category page: search only here, in the page
    searchTimer = setTimeout(async () => {
      const q = qbox.value.trim();
      if (IS_SEARCH) history.replaceState(null, "", "/search?q=" + encodeURIComponent(q));
      if (!q) {
        searchQ = ""; searchSeq++;
        if (!IS_SEARCH) {  // category or home page: put the page back as it was
          if (savedContent !== null) { $("main.content").innerHTML = savedContent; savedContent = null; }
          if (savedSidebar !== null) { $("#themes").innerHTML = savedSidebar; savedSidebar = null; }
          window.bgSyncFilter?.(); if (CATEGORY) refresh();
        }
        else runSearch("");
        return;
      }
      if (!searchQ && !IS_SEARCH && savedContent === null) { savedContent = $("main.content").innerHTML; savedSidebar = $("#themes").innerHTML; }
      searchQ = q;
      runSearch(q).catch((e) => console.warn(e));
    }, 180);
  });
  qbox.addEventListener("keydown", (e) => { if (e.key === "Escape") { qbox.value = ""; qbox.dispatchEvent(new Event("input")); } });
}
// ---------------------------------------------------------------- #entry=<key>: scroll to a card
function focusEntry() {
  const m = location.hash.match(/^#entry=(.+)$/);
  if (!m) return;
  const key = decodeURIComponent(m[1]);
  const all = [...document.querySelectorAll(`.entry[data-key="${CSS.escape(key)}"]`)];
  // a starred entry is shown twice; prefer the copy in its own theme
  const ent = all.find((e) => !e.closest(".starred-box")) || all[0];
  if (!ent) return;
  let box = ent.querySelector(".title-box");
  if (!box.offsetParent) {  // hidden by a filter: show everything on this page (saved setting unchanged)
    window.bgFilterShowAll?.();
  }
  const go = () => box.scrollIntoView({ block: "center" });
  go(); setTimeout(go, 400); setTimeout(go, 1200);  // lazy images shift the layout while loading
  box.classList.remove("flash"); void box.offsetWidth; box.classList.add("flash");
}
window.addEventListener("hashchange", focusEntry);
setTimeout(focusEntry, 50);
connect();

$("#catsel")?.addEventListener("change", (e) => (location.href = e.target.value ? "/c/" + encodeURIComponent(e.target.value) : "/"));
$("#newentry")?.addEventListener("click", () => window.open("/new" + (CATEGORY ? "?category=" + encodeURIComponent(CATEGORY) : ""), "_blank"));

// ---------------------------------------------------------------- theme stars
document.addEventListener("click", async (ev) => {
  const b = ev.target.closest(".theme-star");
  if (!b) return;
  ev.preventDefault();
  const on = b.dataset.on === "1", theme = b.dataset.theme;
  try {
    await post("theme/star", { category: CATEGORY, theme, star: on });
    toast((on ? "★ Starred theme " : "☆ Unstarred theme ") + theme); refresh();
  } catch (e) { alert(e.message); }
});

// ---------------------------------------------------------------- notes (bib field `biji`)
function noteEditor(key, index, text) {
  const isNew = index == null;
  const bg = modal(`<h3>${isNew ? "New note" : "Edit note"}</h3><small>${esc(key)}</small>
    <textarea id="n-text" class="note-input" placeholder="Write your note…">${esc(text || "")}</textarea>
    <div class="btns"><button id="n-cancel">Cancel</button><button id="n-save" class="primary">Save</button></div>`);
  const ta = bg.querySelector("#n-text"); setTimeout(() => ta.focus(), 30);
  const save = async () => {
    const t = ta.value.trim();
    if (!t) return alert("The note is empty.");
    try {
      await post("entry/note", isNew ? { key, text: t } : { key, index, text: t });
      bg.remove(); toast(isNew ? "Note added" : "Note saved"); refresh();
    } catch (e) { alert(e.message); }
  };
  bg.querySelector("#n-save").onclick = save;
  bg.querySelector("#n-cancel").onclick = () => bg.remove();
  ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) save(); if (e.key === "Escape") bg.remove(); });
}
document.addEventListener("click", async (ev) => {
  const del = ev.target.closest(".note-del");
  const box = ev.target.closest(".note[data-i]");
  if (!del && !box) return;
  ev.preventDefault(); ev.stopPropagation();
  const key = (del || box).closest(".entry").dataset.key;
  if (del) {
    const preview = del.closest(".note").querySelector(".note-text").textContent.slice(0, 120);
    if (!confirm(`Delete this note from ${key}?\n\n“${preview}”\n\nThis cannot be undone.`)) return;
    try { await post("entry/note", { key, index: +del.dataset.i, delete: true }); toast("Note deleted"); refresh(); }
    catch (e) { alert(e.message); }
    return;
  }
  noteEditor(key, +box.dataset.i, box.querySelector(".note-text").textContent);
}, true);

// ---------------------------------------------------------------- image mark-up (imgedit.js)
document.addEventListener("click", (ev) => {
  const b = ev.target.closest(".img-edit");
  if (!b) return;
  ev.preventDefault(); ev.stopPropagation();
  const key = b.closest(".entry").dataset.key, file = b.dataset.file;
  const src = b.closest(".image").querySelector("img").getAttribute("src").split("?")[0];
  window.bgEditImage(src, {
    title: file,
    onSave: async (blob) => {
      const r = await fetch(`/api/entry/replace-image?key=${encodeURIComponent(key)}&file=${encodeURIComponent(file)}`, { method: "POST", body: blob });
      const j = await r.json(); if (!r.ok) throw new Error(j.error);
      toast("Image saved"); refresh();
    },
  });
}, true);

// ---------------------------------------------------------------- image delete
document.addEventListener("click", async (ev) => {
  const b = ev.target.closest(".img-del");
  if (!b) return;
  ev.preventDefault(); ev.stopPropagation();
  const key = b.closest(".entry").dataset.key, file = b.dataset.file;
  if (!confirm(`Delete this image?\n${file}\n(moved to Library/.trash, recoverable)`)) return;
  try { await post("entry/remove-file", { key, file }); toast("Image deleted"); refresh(); }
  catch (e) { alert(e.message); }
}, true);

// ---------------------------------------------------------------- drag images to reorder
let imgDrag = null;
document.addEventListener("dragstart", (ev) => {
  const im = ev.target.closest?.(".image[draggable=true]");
  if (!im) return;
  const entry = im.closest(".entry");
  imgDrag = { el: im, entry, before: [...entry.querySelectorAll(".image img")].map((i) => i.dataset.file) };
  ev.dataTransfer.effectAllowed = "move";
  ev.dataTransfer.setData("text/x-bg-image", im.querySelector("img").dataset.file);
  setTimeout(() => im.classList.add("dragging"), 0);
});
document.addEventListener("dragover", (ev) => {
  if (!imgDrag) return;
  const over = ev.target.closest?.(".image");
  if (!over || over.closest(".entry") !== imgDrag.entry) return;
  ev.preventDefault();
  if (over === imgDrag.el) return;
  const r = over.getBoundingClientRect();
  const after = ev.clientX > r.left + r.width / 2;
  over.parentNode.insertBefore(imgDrag.el, after ? over.nextSibling : over);
});
document.addEventListener("drop", (ev) => { if (imgDrag) ev.preventDefault(); }, true);
document.addEventListener("dragend", async () => {
  if (!imgDrag) return;
  const { el, entry, before } = imgDrag;
  imgDrag = null;
  el.classList.remove("dragging");
  const after = [...entry.querySelectorAll(".image img")].map((i) => i.dataset.file);
  if (after.join("\n") === before.join("\n")) return;
  try {
    await post("entry/reorder", { key: entry.dataset.key, order: after });
    toast("Images reordered"); refresh();
  } catch (e) { alert(e.message); refresh(); }
});

// ---------------------------------------------------------------- card actions
document.addEventListener("click", async (ev) => {
  const btn = ev.target.closest(".tools button, button.star-badge");
  if (!btn) return;
  ev.preventDefault(); ev.stopPropagation();
  const key = btn.closest(".entry").dataset.key;
  const act = btn.dataset.act;
  try {
    if (act === "complete") {
      const on = btn.dataset.on === "1";
      await post("entry/complete", { key, complete: on }); toast((on ? "✓ Marked complete: " : "↺ Back to automatic: ") + key); refresh(); return;
    }
    if (act === "pending") {
      const on = btn.dataset.on === "1";
      await post("entry/pending", { key, pending: on }); toast((on ? "⏸ Pending: " : "▶ No longer pending: ") + key); refresh(); return;
    }
    if (act === "star") {
      const on = btn.textContent.trim() === "☆";
      await post("entry/star", { key, star: on }); toast((on ? "★ Starred " : "☆ Unstarred ") + key); refresh(); return;
    }
    if (act === "copy") return copyBibtex(key, ev.shiftKey);
    if (act === "note") return noteEditor(key, null, "");
    if (act === "reveal") { await post("entry/reveal", { key }); return; }
    if (act === "edit") return editEntry(key);
    if (act === "attach") return pickFiles(key);
    if (act === "delete") {
      if (!confirm(`Delete ${key}?\nThe entry and its files go to Library/.trash (recoverable).`)) return;
      await post("entry/delete", { key }); toast("Deleted " + key); refresh();
    }
  } catch (e) { alert(e.message); }
});

async function attachFiles(key, files) {
  for (const f of files) {
    await api(`entry/attach?key=${encodeURIComponent(key)}&filename=${encodeURIComponent(f.name)}`, { method: "POST", body: f });
  }
  const pdf = files.some((f) => f.name.toLowerCase().endsWith(".pdf"));
  toast(pdf ? `PDF set for ${key} (renamed; any previous PDF moved to .trash)` : `Attached ${files.length} file(s) to ${key}`, 3500);
  refresh();
}
function pickFiles(key) {
  const inp = document.createElement("input"); inp.type = "file"; inp.multiple = true; inp.accept = ".pdf,image/*";
  inp.onchange = () => attachFiles(key, [...inp.files]).catch((e) => alert(e.message));
  inp.click();
}
// drag & drop files onto a card
let dropTarget = null;
document.addEventListener("dragover", (ev) => {
  const ent = ev.target.closest?.(".entry");
  if (!ent || !ev.dataTransfer.types.includes("Files")) return;
  ev.preventDefault();
  if (dropTarget !== ent) { dropTarget?.classList.remove("drop"); dropTarget = ent; ent.classList.add("drop"); }
});
document.addEventListener("dragleave", (ev) => { if (!ev.relatedTarget) { dropTarget?.classList.remove("drop"); dropTarget = null; } });
document.addEventListener("drop", (ev) => {
  const ent = ev.target.closest?.(".entry");
  dropTarget?.classList.remove("drop"); dropTarget = null;
  if (!ent || !ev.dataTransfer.files.length) return;
  ev.preventDefault();
  attachFiles(ent.dataset.key, [...ev.dataTransfer.files]).catch((e) => alert(e.message));
});

// ---------------------------------------------------------------- edit modal
function modal(html) {
  const bg = document.createElement("div"); bg.className = "modal-bg";
  bg.innerHTML = `<div class="modal">${html}</div>`;
  bg.addEventListener("mousedown", (e) => { if (e.target === bg) bg.remove(); });
  document.body.appendChild(bg);
  return bg;
}

function keyOf(bibtex) { const m = bibtex.match(/@\w+\s*\{\s*([^,\s]+)\s*,/); return m ? m[1] : ""; }
function setKey(bibtex, key) { return bibtex.replace(/(@\w+\s*\{\s*)([^,\s]+)(\s*,)/, `$1${key}$3`); }
function splitKey(key) {
  const m = key.match(/^(.*?)-(\d{4})-(.*?)(-\d+)?$/);
  return m ? { author: m[1], year: m[2], theme: m[3] } : { author: "", year: "", theme: "" };
}

async function editEntry(key) {
  const [v, cats] = await Promise.all([api("entry?key=" + encodeURIComponent(key)), api("categories")]);
  const p = splitKey(key);
  const thumbs = v.images.map((f) => `<div data-file="${esc(f)}" draggable="true"><img src="/files/${encodeURIComponent(v.category)}/${encodeURIComponent(f)}"><button data-rm="${esc(f)}">×</button></div>`).join("");
  const bg = modal(`
    <h3>Edit ${esc(key)}</h3>
    <div class="row">
      <div><label>Category</label><select id="m-cat">${cats.map((c) => `<option${c.name === v.category ? " selected" : ""}>${esc(c.name)}</option>`).join("")}</select></div>
      <div><label>Author (key)</label><input id="m-author" value="${esc(p.author)}"></div>
      <div><label>Year</label><input id="m-year" value="${esc(p.year)}"></div>
      <div><label>Theme</label><input id="m-theme" list="m-themes" value="${esc(p.theme)}"><datalist id="m-themes"></datalist></div>
    </div>
    <label>New key: <b id="m-key">${esc(key)}</b> &nbsp; <small>(changing the key or category renames / moves the PDF and images)</small></label>
    <label>BibTeX</label><textarea id="m-bib">${esc(v.bibtex)}</textarea>
    <label>PDF</label><div class="pdfrow"><span>${esc(v.pdf || "none")}</span>${v.pdf ? '<button id="m-delpdf" title="Move this PDF to Library/.trash and unlink it (the entry stays)">Delete PDF</button>' : ""}</div>
    <label>Images (drag to reorder)</label><div class="thumbs" id="m-thumbs">${thumbs || "<small>none</small>"}</div>
    <div class="err" id="m-err"></div>
    <div class="btns">
      <button id="m-refresh" title="Add fields missing from this entry, looked up by DOI">Fill missing fields via DOI</button>
      <span style="flex:1"></span>
      <button id="m-cancel">Cancel</button><button class="primary" id="m-save">Save</button>
    </div>`);
  const bib = $("#m-bib", bg), err = $("#m-err", bg);
  const loadThemes = async () => {
    const ts = await api("themes?category=" + encodeURIComponent($("#m-cat", bg).value));
    $("#m-themes", bg).innerHTML = ts.map((t) => `<option value="${esc(t.theme)}">`).join("");
  };
  loadThemes();
  let tmr;
  const rekey = () => {
    clearTimeout(tmr);
    tmr = setTimeout(async () => {
      const a = $("#m-author", bg).value, y = $("#m-year", bg).value, t = $("#m-theme", bg).value;
      const same = a === p.author && y === p.year && t === p.theme;
      const k = same ? key : (await api(`suggest-key?author=${encodeURIComponent(a)}&year=${encodeURIComponent(y)}&theme=${encodeURIComponent(t)}&exclude=${encodeURIComponent(key)}`)).key;
      $("#m-key", bg).textContent = k; bib.value = setKey(bib.value, k);
    }, 250);
  };
  ["#m-author", "#m-year", "#m-theme"].forEach((s) => $(s, bg).addEventListener("input", rekey));
  $("#m-cat", bg).addEventListener("change", loadThemes);
  bib.addEventListener("input", () => ($("#m-key", bg).textContent = keyOf(bib.value)));
  $("#m-cancel", bg).onclick = () => bg.remove();
  $("#m-delpdf", bg)?.addEventListener("click", async () => {
    if (!confirm(`Delete the PDF of ${key}?\n${v.pdf}\n\nIt moves to Library/.trash (recoverable). The entry, its BibTeX and images stay.`)) return;
    try {
      await post("entry/remove-file", { key, file: v.pdf });
      bg.remove(); toast("PDF deleted from " + key); refresh();
    } catch (e) { err.textContent = e.message; }
  });
  $("#m-refresh", bg).onclick = async () => {
    try {
      const r = await post("entry/refresh", { key, bibtex: bib.value });
      const n = Object.keys(r.added).length;
      if (!n) return toast("Nothing missing");
      bib.value = r.bibtex;
      toast(`Added ${n} field(s): ${Object.keys(r.added).join(", ")}. Review and Save.`);
    } catch (e) { err.textContent = e.message; }
  };
  // thumbnails: remove + reorder
  const thumbsEl = $("#m-thumbs", bg);
  let order = null, dragEl = null;
  thumbsEl.addEventListener("click", async (e) => {
    const f = e.target.dataset?.rm; if (!f) return;
    if (!confirm("Remove image " + f + "?")) return;
    await post("entry/remove-file", { key, file: f }); e.target.parentElement.remove();
  });
  thumbsEl.addEventListener("dragstart", (e) => { dragEl = e.target.closest("[data-file]"); });
  thumbsEl.addEventListener("dragover", (e) => {
    e.preventDefault(); const over = e.target.closest("[data-file]");
    if (dragEl && over && over !== dragEl) { thumbsEl.insertBefore(dragEl, over.compareDocumentPosition(dragEl) & 4 ? over : over.nextSibling); order = true; }
  });
  $("#m-save", bg).onclick = async () => {
    err.textContent = "";
    try {
      if (order) {
        const imgs = [...thumbsEl.querySelectorAll("[data-file]")].map((d) => d.dataset.file);
        await post("entry/reorder", { key, order: [v.pdf, ...imgs].filter(Boolean) });
        // keep textarea in sync with the reordered file field
        const fresh = await api("entry?key=" + encodeURIComponent(key));
        const fileLine = fresh.bibtex.match(/\tfile = \{.*\},?\n/);
        if (fileLine) bib.value = bib.value.replace(/\tfile = \{.*\},?\n/, fileLine[0]);
      }
      const r = await post("entry/update", { key, bibtex: bib.value, category: $("#m-cat", bg).value });
      bg.remove(); toast("Saved " + r.key);
      if (r.category !== CATEGORY) toast(`Moved to ${r.category}`);
      refresh();
    } catch (e) { err.textContent = e.message; }
  };
}

// ---------------------------------------------------------------- copy BibTeX
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); }
  catch { const t = document.createElement("textarea"); t.value = text; document.body.appendChild(t); t.select(); document.execCommand("copy"); t.remove(); }
}
async function copyBibtex(key, latex) {
  const r = await fetch(`/api/entry/bibtex?key=${encodeURIComponent(key)}${latex ? "&latex=1" : ""}`);
  if (!r.ok) throw new Error((await r.json()).error);
  await copyText(await r.text());
  toast(`Copied ${latex ? "LaTeX-encoded " : ""}BibTeX of ${key}`);
}

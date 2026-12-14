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

// ---------------------------------------------------------------- recently used entries
// Any click on a card (its key, an image, a note, a tool button, the PDF link…) marks the entry as
// recently used; the new-entry page offers the last ones when linking a PDF. Per browser (localStorage).
function markRecent(key) {
  if (!key) return;
  try {
    const list = JSON.parse(localStorage.getItem("bg-recent") || "[]").filter((k) => k !== key);
    localStorage.setItem("bg-recent", JSON.stringify([key, ...list].slice(0, 20)));
  } catch {}
}
for (const t of ["click", "auxclick"])
  document.addEventListener(t, (ev) => markRecent(ev.target.closest?.(".entry[data-key]")?.dataset.key), true);

// ---------------------------------------------------------------- live refresh
let refreshing = false;
async function refresh() {
  if (searchQ) return runSearch(searchQ);
  const home = location.pathname === "/", all = location.pathname === "/all";
  if (refreshing || (!CATEGORY && !home && !all)) return;
  refreshing = true;
  try {
    const main = $("main.content"), y = main.scrollTop;
    const f = CATEGORY ? await api("fragment?category=" + encodeURIComponent(CATEGORY)) : await api(home ? "home-html" : "all-html");
    $("#themes").innerHTML = f.sidebar;
    main.innerHTML = f.content;
    window.bgSyncFilter?.();
    window.bgSortList?.();
    main.scrollTop = y;
  } catch (e) {
    // this category was removed (its last entry deleted or moved away): go to the landing page
    if (CATEGORY && /Unknown category/.test(e.message)) { location.href = "/"; return; }
    console.warn(e);
  }
  refreshing = false;
}
// Live updates. Chrome allows only 6 connections to one server, and an EventSource holds one for good:
// with a connection per tab, six gallery tabs left nothing for images and PDFs ("the image does not load").
// So one tab (the holder of a Web Lock) keeps the only EventSource and relays its messages to the other
// tabs over a BroadcastChannel; when that tab closes, the lock passes to another tab, which reconnects.
function connect() {
  const setLive = (on) => $("#live")?.classList.toggle("on", !!on);
  const handle = (m) => {
    if (m.type !== "change") return;
    if (searchQ) { runSearch(searchQ); return; }
    if (CATEGORY) { if (m.categories.includes(CATEGORY)) { refresh(); toast("Updated"); } }
    else if (!IS_SEARCH) { refresh(); toast("Updated"); }  // Landing Page / All Entries page: in place, keeping the scroll
  };
  const own = () => {  // this tab's own connection
    const es = new EventSource("/events");
    es.onopen = () => { setLive(true); bc?.postMessage({ kind: "live", on: true }); };
    es.onerror = () => { setLive(false); bc?.postMessage({ kind: "live", on: false }); };
    es.onmessage = (ev) => { const m = JSON.parse(ev.data); handle(m); bc?.postMessage({ kind: "msg", m }); };
    return es;
  };
  const bc = window.BroadcastChannel ? new BroadcastChannel("bibgallery-events") : null;
  if (!bc || !navigator.locks) { own(); return; }
  let leader = null;
  bc.onmessage = (ev) => {
    const d = ev.data || {};
    if (d.kind === "msg") handle(d.m);
    else if (d.kind === "live") setLive(d.on);
    else if (d.kind === "ask" && leader) bc.postMessage({ kind: "live", on: leader.readyState === 1 });
  };
  bc.postMessage({ kind: "ask" });  // the current connection holder answers with its state
  navigator.locks.request("bibgallery-events", () => new Promise(() => { leader = own(); }));  // held until this tab closes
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
  window.bgSortList?.();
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
  const inList = document.documentElement.dataset.view === "list" && document.querySelector(".list-view");
  const all = [...document.querySelectorAll(`${inList ? "tr" : "div"}.entry[data-key="${CSS.escape(key)}"]`)];
  // a starred entry is shown twice; prefer the copy in its own theme
  window.bgSyncFilter?.();  // make sure the saved filters are applied before looking
  const shown = all.filter((e) => !e.classList.contains("f-out"));
  const ent = shown.find((e) => !e.closest(".starred-box")) || shown[0];
  if (!ent) {  // the current filters hide it: say so, keep the filters, stay at the top
    if (all.length) {
      const why = window.bgFilterReason?.(all[0]) || [];
      toast(`${key} is hidden by the current filter${why.length ? " (" + why.join(", ") + ")" : ""}`, 5000);
    }
    $("main.content").scrollTop = 0;
    history.replaceState(null, "", location.pathname + location.search);
    return;
  }
  let box = inList ? ent : ent.querySelector(".title-box");
  const go = () => box.scrollIntoView({ block: "center" });
  go(); setTimeout(go, 400); setTimeout(go, 1200);  // lazy images shift the layout while loading
  box.classList.remove("flash"); void box.offsetWidth; box.classList.add("flash");
}
window.addEventListener("hashchange", focusEntry);
setTimeout(focusEntry, 50);
connect();

$("#catsel")?.addEventListener("change", (e) => {
  const v = e.target.value;
  location.href = v === "__all" ? "/all" : v ? "/c/" + encodeURIComponent(v) : "/";
});
$("#newentry")?.addEventListener("click", () => window.open("/new" + (CATEGORY ? "?category=" + encodeURIComponent(CATEGORY) : ""), "_blank"));

// ---------------------------------------------------------------- unstar all (the starred entries the filters show)
document.addEventListener("click", async (ev) => {
  const b = ev.target.closest(".unstar-all");
  if (!b) return;
  ev.preventDefault();
  const keys = [...new Set([...document.querySelectorAll(".starred-box .entry:not(.f-out)")].map((e) => e.dataset.key))];
  if (!keys.length) return toast("No starred entry is shown");
  const all = document.querySelectorAll(".starred-box .entry").length;
  if (!confirm(`Unstar ${keys.length} ${keys.length === 1 ? "entry" : "entries"}`
      + (keys.length < all ? ` (the ones shown now; ${all - keys.length} hidden by the filters stay starred)` : "") + "?")) return;
  try {
    const r = await post("entries/star", { keys, star: false });
    toast(`☆ Unstarred ${r.changed.length} ${r.changed.length === 1 ? "entry" : "entries"}`); refresh();
  } catch (e) { alert(e.message); }
});

// ---------------------------------------------------------------- theme stars (and category stars)
// the category menu (#catsel, outside the refreshed part of the page): starred categories first, as the server draws it
async function resortCatsel() {
  const sel = $("#catsel");
  if (!sel) return;
  const cats = await api("categories").catch(() => null);
  if (!cats) return;
  const opt = (c) => [...sel.options].find((o) => o.value === c.name);
  cats.sort((a, b) => !!b.star - !!a.star || a.name.localeCompare(b.name)).forEach((c) => {
    const o = opt(c);
    if (!o) return;
    o.toggleAttribute("data-star", !!c.star);
    sel.appendChild(o);  // after Landing Page / All Entries, in the new order
  });
}
document.addEventListener("click", async (ev) => {
  const b = ev.target.closest(".theme-star");
  if (!b) return;
  ev.preventDefault();
  ev.stopPropagation();  // a category's star sits in its landing-page tile (a link)
  const on = b.dataset.on === "1", theme = b.dataset.theme;
  if (b.dataset.category != null) {  // landing page / All Entries: a category's star
    try {
      await post("category/star", { category: b.dataset.category, star: on });
      toast((on ? "★ Starred category " : "☆ Unstarred category ") + b.dataset.category.replace(/-/g, " ")); refresh();
      resortCatsel();
    } catch (e) { alert(e.message); }
    return;
  }
  try {
    await post("theme/star", { category: CATEGORY, theme, star: on });
    toast((on ? "★ Starred theme " : "☆ Unstarred theme ") + theme); refresh();
  } catch (e) { alert(e.message); }
});

// ---------------------------------------------------------------- rename theme / category
const prettyName = (s) => s.replace(/-/g, " ");
document.addEventListener("click", async (ev) => {
  const b = ev.target.closest(".theme-rename");
  if (!b) return;
  ev.preventDefault();
  const theme = b.dataset.theme;
  const name = prompt(`Rename theme "${prettyName(theme)}" in ${prettyName(CATEGORY)} to:\n`
    + "(every key Author-Year-" + theme + " becomes Author-Year-<new>, and its PDF/images are renamed;"
    + " an existing theme name merges the two)", prettyName(theme));
  if (name == null || !name.trim() || name.trim() === prettyName(theme)) return;
  if (!confirm("Citation keys will change. Papers that cite the old keys (\\cite / @key) will need updating.\n\nRename?")) return;
  try {
    const r = await post("theme/rename", { category: CATEGORY, theme, name });
    const n = Object.keys(r.renamed).length;
    toast(`Renamed theme → ${prettyName(r.theme)} (${n} key${n === 1 ? "" : "s"})`, 4000);
    console.log("BibGallery renamed keys", r.renamed);
    await refresh();
    document.getElementById(r.theme)?.scrollIntoView();
  } catch (e) { alert(e.message); }
});
$("#catrename")?.addEventListener("click", async () => {
  const name = prompt(`Rename category "${prettyName(CATEGORY)}" to:\n(renames the folder and its .bib; keys stay the same)`, prettyName(CATEGORY));
  if (name == null || !name.trim() || name.trim() === prettyName(CATEGORY)) return;
  try {
    let r = await post("category/rename", { category: CATEGORY, name });
    if (r.exists) {  // that category is there already: offer to merge this one into it
      const n = r.count;
      if (!confirm(`A category "${prettyName(r.exists)}" already exists (${n} entr${n === 1 ? "y" : "ies"}).\n\n`
        + `Merge "${prettyName(CATEGORY)}" into it? Every entry and file moves there (keys stay the same), `
        + `and the empty "${prettyName(CATEGORY)}" folder goes to the trash.`)) return;
      r = await post("category/rename", { category: CATEGORY, name, merge: true });
    }
    location.href = "/c/" + encodeURIComponent(r.name);
  } catch (e) { alert(e.message); }
});

// ---------------------------------------------------------------- notes (bib field `biji`)
function noteEditor(key, index, text) {
  const isNew = index == null;
  const bg = modal(`<h3>${isNew ? "New note" : "Edit note"}</h3><small>${esc(key)}</small>
    <textarea id="n-text" class="note-input" placeholder="Write your note…">${esc(text || "")}</textarea>
    <div class="btns">${isNew ? "" : `<button id="n-del" class="danger">Delete</button><span style="flex:1"></span>`}<button id="n-cancel">Cancel</button><button id="n-save" class="primary">Save</button></div>`);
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
  const delBtn = bg.querySelector("#n-del");
  if (delBtn) delBtn.onclick = async () => {
    if (!confirm(`Delete this note from ${key}?\n\n“${(text || "").slice(0, 120)}”\n\nThis cannot be undone.`)) return;
    try { await post("entry/note", { key, index, delete: true }); bg.remove(); toast("Note deleted"); refresh(); }
    catch (e) { alert(e.message); }
  };
  ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) save(); if (e.key === "Escape") bg.remove(); });
}
document.addEventListener("click", async (ev) => {
  if (ev.target.closest(".att-pdf")) return;  // the small "open the PDF" link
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
// click an image (card or list) to mark it up; its small buttons open the PDF / delete it
document.addEventListener("click", (ev) => {
  const b = ev.target.closest(".image img[data-file], .limg img[data-file]");
  if (!b || !b.closest(".entry")) return;
  ev.preventDefault(); ev.stopPropagation();
  const key = b.closest(".entry").dataset.key, file = b.dataset.file;
  const src = b.getAttribute("src").split("?")[0];
  window.bgEditImage(src, {
    title: file,
    onSave: async (blob) => {
      const r = await fetch(`/api/entry/replace-image?key=${encodeURIComponent(key)}&file=${encodeURIComponent(file)}`, { method: "POST", body: blob });
      const j = await r.json(); if (!r.ok) throw new Error(j.error);
      toast("Image saved"); refresh();
    },
    onDelete: async () => { await post("entry/remove-file", { key, file }); toast("Image deleted"); refresh(); },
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

// ---------------------------------------------------------------- drag attachments to reorder
// notes among notes, images among images: notes are always shown before images
let imgDrag = null;
const ITEM_SEL = ".image[draggable=true], .note[draggable=true]";
const itemTokens = (entry) => [...entry.querySelectorAll(":scope > .image, :scope > .note[data-i]")]
  .map((x) => x.classList.contains("note") ? { note: +x.dataset.i } : { image: x.querySelector("img").dataset.file });
document.addEventListener("dragstart", (ev) => {
  const im = ev.target.closest?.(ITEM_SEL);
  if (!im) return;
  const entry = im.closest(".entry");
  imgDrag = { el: im, entry, before: JSON.stringify(itemTokens(entry)) };
  ev.dataTransfer.effectAllowed = "move";
  ev.dataTransfer.setData("text/x-bg-item", "1");
  setTimeout(() => im.classList.add("dragging"), 0);
});
document.addEventListener("dragover", (ev) => {
  if (!imgDrag) return;
  const over = ev.target.closest?.(".image, .note[data-i]");
  if (!over || over.closest(".entry") !== imgDrag.entry) return;
  if (over.classList.contains("note") !== imgDrag.el.classList.contains("note")) return;  // stay in its group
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
  const items = itemTokens(entry);
  if (JSON.stringify(items) === before) return;
  try {
    await post("entry/arrange", { key: entry.dataset.key, items });
    toast("Reordered"); refresh();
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

// list view: double-click a row to edit it (not on links / buttons)
document.addEventListener("dblclick", (ev) => {
  const tr = ev.target.closest("tr.entry");
  if (!tr || ev.target.closest("a, button, .note, .limg")) return;
  window.getSelection()?.removeAllRanges();
  editEntry(tr.dataset.key);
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
  // a click outside closes it, unless it has unsaved changes (bg.isDirty) the user wants to keep
  bg.addEventListener("mousedown", (e) => {
    if (e.target !== bg) return;
    if (bg.isDirty?.() && !confirm("Discard unsaved changes?")) return;
    bg.remove();
  });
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
  // attachments: notes (white cards) before images; drag within each group, × removes at once
  const attachHtml = (v) => [
    ...(v.notes || []).map((n, i) => `<div class="m-note" data-note="${i}" draggable="true" title="${esc(n)}"><span>${esc(n)}</span><button data-rmnote="${i}" title="Delete this note">×</button></div>`),
    ...v.images.map((f) => `<div data-file="${esc(f)}" draggable="true"><img src="/files/${encodeURIComponent(v.category)}/${encodeURIComponent(f)}?v=${(v.image_ver || {})[f] || ""}"><button data-rm="${esc(f)}" title="Delete this image">×</button></div>`),
  ].join("") || "<small>none</small>";
  const bg = modal(`
    <h3>Edit ${esc(key)}</h3>
    <div class="row">
      <div><label>Category</label><select id="m-cat">${cats.map((c) => `<option${c.name === v.category ? " selected" : ""} data-note="${c.entries} ${c.entries === 1 ? "entry" : "entries"}">${esc(c.name)}</option>`).join("")}</select></div>
      <div><label>Author (key)</label><input id="m-author" value="${esc(p.author)}"></div>
      <div><label>Year</label><input id="m-year" value="${esc(p.year)}"></div>
      <div><label>Theme</label><input id="m-theme" list="m-themes" value="${esc(p.theme)}"><datalist id="m-themes"></datalist></div>
    </div>
    <label>New key: <b id="m-key">${esc(key)}</b> &nbsp; <small>(changing the key or category renames / moves the PDF and images)</small></label>
    <label>BibTeX</label><textarea id="m-bib">${esc(v.bibtex)}</textarea>
    <div class="doirow"><input id="m-doi" placeholder="DOI or doi.org link" value="${esc(v.doi || "")}"><button id="m-bydoi" title="Replace the BibTeX above with the DOI's record (Crossref / doi.org). Notes, images, PDF, star and theme stay; review and Save.">Replace BibTeX with DOI</button><button id="m-publisher" title="Open the DOI's page (the publisher's) in a new tab">Publisher’s page ↗</button></div>
    <label>PDF</label><div class="pdfrow"><span id="m-pdfname">${esc(v.pdf || "none")}</span>${v.pdf ? '<button id="m-delpdf" title="Move this PDF to Library/.trash and unlink it (the entry stays)">Delete PDF</button>' : '<button id="m-findpdf" title="Look for a free, legal copy (arXiv, Semantic Scholar, Unpaywall, OpenAlex) by the saved entry\'s DOI or title, and attach it">Find PDF</button>'}</div>
    <div class="findmsg" id="m-findmsg"></div>
    <label>Attachments <small>(notes, then images; drag to reorder)</small></label><div class="thumbs" id="m-thumbs">${attachHtml(v)}</div>
    <div class="err" id="m-err"></div>
    <div class="btns">
      <button id="m-refresh" title="Add fields missing from this entry, looked up by DOI">Fill missing fields via DOI</button>
      <span style="flex:1"></span>
      <button id="m-cancel">Cancel</button><button class="primary" id="m-save">Save</button>
    </div>`);
  const bib = $("#m-bib", bg), err = $("#m-err", bg);
  const loadThemes = async () => {
    const ts = await api("themes?category=" + encodeURIComponent($("#m-cat", bg).value));
    $("#m-themes", bg).innerHTML = ts.map((t) => `<option value="${esc(t.theme)}" label="${t.count} ${t.count === 1 ? "entry" : "entries"}">`).join("");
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
  const bibStart = bib.value;
  bg.isDirty = () => bib.value !== bibStart || order != null;
  $("#m-cancel", bg).onclick = () => { if (!bg.isDirty() || confirm("Discard unsaved changes?")) bg.remove(); };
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
  const byDoi = async () => {
    const b = $("#m-bydoi", bg), doi = $("#m-doi", bg).value.trim();
    if (!doi) return $("#m-doi", bg).focus();
    b.disabled = true; err.textContent = "";
    try {
      const r = await post("entry/replace-doi", { bibtex: bib.value, doi });
      bib.value = r.bibtex;
      // the key follows the new record's first author and year (theme kept); shown above, applied on Save
      if (r.author_part && r.year && (r.author_part !== $("#m-author", bg).value || r.year !== $("#m-year", bg).value)) {
        $("#m-author", bg).value = r.author_part; $("#m-year", bg).value = r.year; rekey();
      }
      $("#m-save", bg).classList.add("unsaved");
      toast(`BibTeX replaced from ${r.source || "DOI"}: not saved yet. Review, then Save.`, 4000);
    } catch (e) { err.textContent = e.message; }
    b.disabled = false;
  };
  $("#m-bydoi", bg).onclick = byDoi;
  // the publisher's page: the DOI in the box (as typed, or a doi.org link)
  const doiUrl = (d) => { d = String(d || "").trim().replace(/^(https?:\/\/)?(dx\.)?doi\.org\//i, "").replace(/^doi:\s*/i, "");
    return /^10\.\d{4,9}\//.test(d) ? "https://doi.org/" + d.split("/").map(encodeURIComponent).join("/") : ""; };
  const pubBtn = $("#m-publisher", bg), syncPub = () => { pubBtn.disabled = !doiUrl($("#m-doi", bg).value); };
  syncPub(); $("#m-doi", bg).addEventListener("input", syncPub);
  pubBtn.onclick = () => window.open(doiUrl($("#m-doi", bg).value), "_blank");
  // no PDF yet: an open-access copy, attached at once (the BibTeX box then shows its file link)
  $("#m-findpdf", bg)?.addEventListener("click", async (e) => {
    const b = e.target, out = $("#m-findmsg", bg);
    b.disabled = true; out.textContent = "Looking for an open-access PDF…";
    try {
      const r = await post("entry/find-oa", { key });
      if (r.found) {
        $("#m-pdfname", bg).textContent = r.pdf; b.remove();
        out.innerHTML = `<span class="ok">✓ Attached from ${esc(r.source)}.</span>`;
        await reload();
        return;
      }
      if (r.doi && !$("#m-doi", bg).value.trim()) { $("#m-doi", bg).value = r.doi; syncPub(); }  // found from the title
      out.innerHTML = `No open-access PDF found${r.doi && r.doi !== norm(v.doi) ? ` (DOI from the title: ${esc(r.doi)})` : ""}.`
        + (doiUrl($("#m-doi", bg).value) ? ` Open the <b>Publisher’s page ↗</b>; there, the BibGallery extension’s red <b>⬇ Save … PDF</b> button opens a New entry page with the PDF, where <b>Link this PDF to it</b> attaches it to this entry.` : "");
      b.disabled = false;
    } catch (x) { out.textContent = x.message; b.disabled = false; }
  });
  const norm = (d) => String(d || "").trim().toLowerCase();
  $("#m-doi", bg).addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); byDoi(); } });
  // attachments: delete (at once) + reorder (saved with Save)
  const thumbsEl = $("#m-thumbs", bg);
  let order = null, dragEl = null, bibOrig = bib.value;
  const reload = async () => {  // after a delete: fresh list, and the BibTeX without the deleted item
    const fresh = await api("entry?key=" + encodeURIComponent(key));
    thumbsEl.innerHTML = attachHtml(fresh); order = null;
    if (bib.value === bibOrig) bib.value = bibOrig = fresh.bibtex;
    else err.textContent = "Deleted. Your unsaved BibTeX edits still list it: Cancel and reopen Edit to start from the saved entry.";
    refresh();
  };
  thumbsEl.addEventListener("click", async (e) => {
    const f = e.target.dataset?.rm, ni = e.target.dataset?.rmnote;
    try {
      if (f != null) {
        if (!confirm("Delete image " + f + "?\n(moved to Library/.trash, recoverable)")) return;
        await post("entry/remove-file", { key, file: f }); await reload();
      } else if (ni != null) {
        const text = e.target.closest(".m-note").querySelector("span").textContent;
        if (!confirm(`Delete this note?\n\n“${text.slice(0, 120)}”\n\nThis cannot be undone.`)) return;
        await post("entry/note", { key, index: +ni, delete: true }); await reload();
      }
    } catch (x) { err.textContent = x.message; }
  });
  thumbsEl.addEventListener("dragstart", (e) => { dragEl = e.target.closest("[data-file], [data-note]"); });
  thumbsEl.addEventListener("dragover", (e) => {
    e.preventDefault(); const over = e.target.closest("[data-file], [data-note]");
    if (!dragEl || !over || over === dragEl || ("note" in over.dataset) !== ("note" in dragEl.dataset)) return;  // notes stay before images
    thumbsEl.insertBefore(dragEl, over.compareDocumentPosition(dragEl) & 4 ? over : over.nextSibling); order = true;
  });
  $("#m-save", bg).onclick = async () => {
    err.textContent = "";
    try {
      let r = await post("entry/update", { key, bibtex: bib.value, category: $("#m-cat", bg).value });
      // every PDF is named '<key> <Title>.pdf': offer the rename when the key or title no longer matches
      // files are named '<key> <Title>.pdf' and '<key> <Title> N.jpg': offer the renames when they no longer match
      const mv = r.renames || [];
      if (mv.length) {
        const list = mv.slice(0, 8).map((m) => `${m.from}\n   → ${m.to}${m.convert ? " (converted to JPEG)" : ""}`).join("\n")
          + (mv.length > 8 ? `\n… and ${mv.length - 8} more` : "");
        if (confirm(`Rename ${mv.length} file${mv.length === 1 ? "" : "s"} to match the entry?\n\n${list}`)) {
          try { r = await post("entry/fix-names", { key: r.key }); }
          catch (e) { toast("Files not renamed: " + e.message, 5000); }
        }
      }
      if (order) {  // after the update, so the new key / category is used and the BibTeX does not undo it
        const items = [...thumbsEl.querySelectorAll("[data-file], [data-note]")]
          .map((d) => "note" in d.dataset ? { note: +d.dataset.note } : { image: d.dataset.file });
        await post("entry/arrange", { key: r.key, items });
      }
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

// ---------------------------------------------------------------- update banner (Landing Page)
// A newer BibGallery on GitHub (the service checks at most once a day): a line above the overview, until
// closed for that version (per browser) or the update is done.
if (location.pathname === "/") api("update").then((u) => {
  if (!u.enabled || !u.newer || localStorage.getItem("bg-update-closed") === u.latest) return;
  const b = document.createElement("div"); b.className = "update-banner";
  b.innerHTML = `⬆ <b>BibGallery ${esc(u.latest)}</b> is out (this copy: ${esc(u.current)}). To update, run <code>git pull</code> in the BibGallery folder, then click <b>↻</b> in the extension. <a href="${esc(u.repo)}/commits/main" target="_blank">What's new ↗</a><button title="Hide until the next version">✕</button>`;
  b.querySelector("button").onclick = () => { localStorage.setItem("bg-update-closed", u.latest); b.remove(); };
  $("main.content")?.prepend(b);
}).catch(() => {});

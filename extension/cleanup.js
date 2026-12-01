// Folder clean-up: every file or folder under Library/ that no bib links, one at a time.
// For each one: link it to an entry, make a new entry from it (PDF), move it to .trash, keep it, or skip.
// Also: entries that link more than one PDF (an entry has exactly one): pick the one to keep;
// and entries whose files are not named '<key> <Title>.pdf' / '<key> <Title> N.jpg': rename (images become JPEG) or keep.
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const KIND = { pdf: "PDF", image: "IMG", folder: "DIR", bib: "BIB", other: "FILE", multipdf: "2+PDF", badname: "NAME" };
const STATE = { renamed: "renamed", fixed: "one PDF", linked: "linked", new: "new entry", trashed: "trashed", kept: "kept", skipped: "skipped", waiting: "in new tab" };

let base = "";          // server URL
let items = [];         // current scan + items already decided in this session
let state = {};         // path -> linked | new | trashed | kept | skipped | waiting
let note = {};          // path -> short result text
let cur = 0;            // index into items
let writable = true;
let searchTimer = null;
let noPdf = [];         // entries without a PDF: the fallback list when no suggestion fits
let noPdfCat = null;    // category shown in that list ("" = all)

const fileUrl = (rel) => base + "/files/" + rel.split("/").map(encodeURIComponent).join("/");
const fmtSize = (n) => n < 1024 ? `${n} B` : n < 1 << 20 ? `${(n / 1024).toFixed(0)} KB` : `${(n / (1 << 20)).toFixed(1)} MB`;
const fmtDate = (t) => new Date(t * 1000).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
const isDone = (p) => state[p] && state[p] !== "skipped";

async function scan(keepPos = true) {
  const at = items[cur]?.path;
  let r;
  try { r = await api("cleanup"); }
  catch (e) {
    $("#summary").innerHTML = `<span class="bad">Service not reachable: ${esc(e.message)}</span>`;
    return;
  }
  writable = r.writable;
  noPdf = await api("no-pdf").catch(() => []);
  $("#banner").textContent = writable ? "" : "Read-only: the other machine holds the writer lock, so nothing can be changed here. Take over in Tools if that machine is off.";
  const fresh = new Map(r.items.map((it) => [it.path, it]));
  // items handled in this session stay in the list (greyed); a "new entry" tab that finished removes its file
  const old = items.filter((it) => !fresh.has(it.path) && state[it.path]);
  for (const it of old) if (state[it.path] === "waiting") { state[it.path] = "new"; note[it.path] = "Saved as a new entry; the original went to .trash."; }
  for (const it of items) if (fresh.has(it.path) && state[it.path] && state[it.path] !== "skipped" && state[it.path] !== "waiting") delete state[it.path];
  // by folder, then by paper: "<stem>.pdf" before its images "<stem>.jpg", "<stem>2.jpg"
  const group = (it) => it.dir + "/" + it.name.replace(/\s*\d*\.[^.]*$/, "");
  const cmp = (a, b) => a.localeCompare(b, undefined, { sensitivity: "base", numeric: true });
  items = [...r.items, ...old].sort((a, b) => cmp(group(a), group(b)) || (b.kind === "pdf") - (a.kind === "pdf") || cmp(a.name, b.name));
  cur = Math.max(0, keepPos && at ? items.findIndex((it) => it.path === at) : nextOpen(-1));
  if (cur < 0) cur = 0;
  summary(r.kept);
  renderList();
  renderCur();
}

function nextOpen(from) {
  for (let i = from + 1; i < items.length; i++) if (!state[items[i].path]) return i;
  for (let i = 0; i <= from && i < items.length; i++) if (!state[items[i].path]) return i;
  return -1;
}

function summary(kept) {
  const open = items.filter((it) => !isDone(it.path)).length;
  const done = items.length - open;
  $("#summary").innerHTML = items.length
    ? `<b>${open}</b> item${open === 1 ? "" : "s"} left` + (done ? ` · ${done} handled` : "") + (kept != null ? ` · <span id="nkept">${kept}</span> kept` : "")
    : "Nothing to clean up";
  if (kept != null) summary.kept = kept;
  try { chrome.action.setBadgeText({ text: open ? String(open) : "" }); } catch {}  // keep the toolbar count in step
}

function renderList() {
  let html = "", dir = null;
  items.forEach((it, i) => {
    if (it.dir !== dir) { dir = it.dir; html += `<div class="grp">${esc(dir || "Library (top level)")}</div>`; }
    const s = state[it.path];
    html += `<div class="row${i === cur ? " cur" : ""}${isDone(it.path) ? " done" : ""}" data-i="${i}" title="${esc(it.path)}">
      <span class="kind ${it.kind}">${KIND[it.kind]}</span><span class="nm">${esc(it.name)}</span>${s ? `<span class="badge ${s}">${STATE[s]}</span>` : ""}</div>`;
  });
  html += `<details class="kept" id="keptbox"><summary>Kept items (not asked again)</summary><div id="keptlist" class="muted">…</div></details>`;
  $("#list").innerHTML = html;
  $("#list .row.cur")?.scrollIntoView({ block: "nearest" });
  $("#keptbox").addEventListener("toggle", (e) => e.target.open && loadKept());
}

async function loadKept() {
  const list = await api("cleanup/kept").catch(() => []);
  $("#keptlist").innerHTML = list.length
    ? list.map((p) => `<div class="krow"><span title="${esc(p)}">${esc(p)}</span><button data-unkeep="${esc(p)}"${writable ? "" : " disabled"}>Ask again</button></div>`).join("")
    : "None.";
}

function preview(it) {
  if (it.kind === "image") return `<img src="${esc(fileUrl(it.path))}" alt="">`;
  if (it.kind === "pdf") return `<iframe src="${esc(fileUrl(it.path))}#toolbar=0&view=FitH" title="PDF preview"></iframe>`;
  if (it.kind === "folder") return `<div class="none">Folder with ${it.count} file${it.count === 1 ? "" : "s"} (${fmtSize(it.size)})<br><span class="muted">Folders are handled as a whole: move to trash, keep, or open it in ${navigator.platform.startsWith("Mac") ? "Finder" : "Explorer"}.</span></div>`;
  return `<div class="none">No preview for this file type.</div>`;
}

// entries without a PDF, in the item's category (or another one picked in the menu)
function noPdfBlock(it) {
  const cat = noPdfCat ?? it.category ?? "";
  const cats = [...new Set(noPdf.map((x) => x.category))].sort();
  const list = noPdf.filter((x) => !cat || x.category === cat).sort((a, b) => a.key.localeCompare(b.key));
  return `<div class="sec">No good match? Entries without a PDF in
      <select id="npcat"><option value="">all categories</option>${cats.map((c) => `<option${c === cat ? " selected" : ""}>${esc(c)}</option>`).join("")}</select>
      <span class="muted" style="text-transform:none">(${list.length})</span></div>
    <div class="nplist">${list.map((x) => suggRow(it, { ...x, has_pdf: false }, false)).join("") || '<div class="muted">Every entry here has a PDF.</div>'}</div>`;
}

function multiBlock(it) {
  return `<div class="sec">${it.pdfs.length} PDFs are linked to this entry. An entry has one PDF: keep one, the others go to .trash</div>
    <div class="pdfgrid">${it.pdfs.map((f, i) => `<div class="pdfcol">
      <div class="pdfhead"><b>${i + 1}.</b> <span title="${esc(f.file)}">${esc(f.file)}</span></div>
      <div class="muted">${f.exists ? `${fmtSize(f.size)} · modified ${fmtDate(f.mtime)}${i === 0 ? " · listed first" : ""}` : '<span class="bad">missing on disk</span>'}</div>
      <div class="preview">${f.exists ? `<iframe src="${esc(fileUrl(f.path))}#toolbar=0&view=FitH" title="PDF ${i + 1}"></iframe>` : '<div class="none">File not found</div>'}</div>
      <button class="primary" data-keeppdf="${esc(f.file)}"${writable && f.exists ? "" : " disabled"}>Keep this one</button>
      <button data-reveal="${esc(f.path)}">Show in folder</button></div>`).join("")}</div>`;
}

// files not named '<key> <Title>.pdf' / '<key> <Title> N.jpg': each rename, and a look at the files
function nameBlock(it) {
  const thumb = (m) => /\.pdf$/i.test(m.from) ? "" : `<img src="${esc(fileUrl(it.dir + "/" + m.from))}" alt="" loading="lazy">`;
  return `<div class="sec">Not named “&lt;key&gt; &lt;Title&gt;.pdf” / “&lt;key&gt; &lt;Title&gt; N.jpg”</div>
    ${it.renames.map((m) => `<div class="mvrow">${thumb(m)}<div><div class="mv"><span>${esc(m.from)}</span></div>
      <div class="mv">→ <b>${esc(m.to)}</b>${m.convert ? ' <span class="conv">converted to JPEG</span>' : ""}</div></div></div>`).join("")}
    ${it.pdf_path ? `<div class="preview"><iframe src="${esc(fileUrl(it.pdf_path))}#toolbar=0&view=FitH" title="PDF preview"></iframe></div>` : ""}`;
}

function suggRow(it, x, top) {
  const replace = it.kind === "pdf" && x.has_pdf;
  return `<div class="sugg${top ? " top" : ""}">
    <div class="t"><div><span class="k">${esc(x.key)}</span> <span class="muted">· ${esc(x.category)}${x.year ? " · " + esc(x.year) : ""}</span></div>
      <div class="ti" title="${esc(x.title)}">${esc(x.title)}</div>
      ${x.why ? `<div class="why">${esc(x.why)}</div>` : ""}
      ${replace ? `<div class="warn">Already has a PDF (${esc(x.pdf)}). Linking replaces it; the current one goes to .trash.</div>` : ""}</div>
    ${top && siblings(x.key).length > 1 ? `<button data-linkall="${esc(x.key)}" title="Link every unhandled file whose name starts with ${esc(x.key)}"${writable ? "" : " disabled"}>Link all ${siblings(x.key).length}</button>` : ""}
    <button class="${top ? "primary" : ""}" data-link="${esc(x.key)}" data-replace="${replace ? 1 : ""}"${writable ? "" : " disabled"}>${replace ? "Replace PDF" : "Link"}</button></div>`;
}

// unhandled files named "<key> …" (the strongest suggestion), PDF first so images follow its name
function siblings(key) {
  return items.filter((it) => !state[it.path] && it.suggestions?.[0]?.key === key && it.suggestions[0].score >= 3)
    .sort((a, b) => (b.kind === "pdf") - (a.kind === "pdf"));
}

async function linkAll(key) {
  const list = siblings(key);
  const pdfs = list.filter((it) => it.kind === "pdf");
  const hasPdf = list[0]?.suggestions[0].has_pdf;
  if (pdfs.length > 1) return msg(`${pdfs.length} PDFs start with ${key}; link them one at a time (an entry has one PDF).`, true);
  if (!confirm(`Link ${list.length} files to ${key}?` + (pdfs.length && hasPdf ? `\nThis replaces its current PDF (it goes to Library/.trash).` : ""))) return;
  let n = 0;
  for (const it of list) {
    try {
      refreshPdf(await apiPost("cleanup/link", { path: it.path, key, replace_pdf: it.kind === "pdf" && hasPdf }));
      state[it.path] = "linked"; note[it.path] = `Linked to ${key}.`; n++;
    } catch (e) { msg(`${it.name}: ${e.message}`, true); break; }
  }
  if (n) { const i = nextOpen(cur); if (i >= 0) cur = i; summary(summary.kept); renderList(); renderCur(); msg(`Linked ${n} file(s) to ${key}.`); }
}

function renderCur() {
  const el = $("#cur");
  if (!items.length) {
    el.innerHTML = `<div class="empty"><b>All clean</b>Every file under Library/ is linked from a bib (or kept).</div>`;
    return;
  }
  const it = items[cur], s = state[it.path];
  const open = nextOpen(-1) < 0;
  const ro = writable ? "" : " disabled";
  const fileish = it.kind !== "folder" && it.kind !== "multipdf";
  const strong = (it.suggestions || []).some((x) => x.score >= 2.5);
  el.innerHTML = `
    <div class="nav"><button id="prev" title="Previous (←)">←</button><button id="next" title="Next (→)">→</button>
      <span class="pos">${cur + 1} of ${items.length}${open ? " · <span class=good>all handled</span>" : ""}</span></div>
    <div class="path">${esc(it.dir || "Library")}/</div>
    <div class="fname">${esc(it.name)}</div>
    ${it.kind === "badname" ? `<div class="muted"><b>${esc(it.key)}</b> · ${esc(it.title)}</div>
    ${isDone(it.path) ? `<div class="msg good">${esc(note[it.path])}</div>` : nameBlock(it)
      + `<div class="acts"><button id="rename" class="primary"${ro} title="Rename these files (R)">Rename ${it.renames.length}</button>
         <button id="keep"${ro} title="Keep these names and never ask again (K)">Keep names</button>
         <button id="skip" title="Decide later (S)">Skip</button><span class="sp"></span>
         <button id="reveal" title="Show in Finder / Explorer (F)">Show in folder</button></div>
         <div class="muted" style="margin-top:8px">If the title is wrong, fix the entry first (Edit in the gallery), then Rescan. Keys: <kbd>R</kbd> rename · <kbd>K</kbd> keep · <kbd>S</kbd> skip · <kbd>←</kbd><kbd>→</kbd> move</div>`}
    <div class="msg" id="msg"></div>` : it.kind === "multipdf" ? `<div class="muted">${esc(it.title)}</div>
    ${isDone(it.path) ? `<div class="msg good">${esc(note[it.path])}</div>` : multiBlock(it)
      + `<div class="acts"><button id="skip" title="Decide later (S)">Skip</button></div>
         <div class="muted" style="margin-top:8px">Keys: <kbd>1</kbd>–<kbd>${it.pdfs.length}</kbd> keep that PDF · <kbd>S</kbd> skip · <kbd>←</kbd><kbd>→</kbd> move</div>`}
    <div class="msg" id="msg"></div>` : `
    <div class="muted">${{ pdf: "PDF", image: "Image", folder: "Folder", bib: "BibTeX file (not the category bib)", other: "File" }[it.kind]}
      · ${fmtSize(it.size)} · modified ${fmtDate(it.mtime)}${it.category ? "" : " · outside every category folder"}</div>
    ${isDone(it.path) || s === "waiting" ? `<div class="msg good">${esc(note[it.path] || STATE[s])}</div>` : `
    <div class="preview">${preview(it)}</div>
    ${fileish ? `
      <div class="sec">Link to an entry</div>
      ${(it.suggestions || []).map((x, i) => suggRow(it, x, i === 0)).join("") || '<div class="muted">No entry looks like it. Search below, or make a new entry.</div>'}
      <input id="q" placeholder="Search all entries (key, title, author…)" autocomplete="off" style="margin-top:6px">
      <div id="qres"></div>
      ${strong ? "" : noPdfBlock(it)}` : ""}
    <div class="acts">
      ${it.kind === "pdf" ? `<button id="newentry"${ro} title="Open the new-entry page with this PDF (N)">＋ New entry from this PDF</button>` : ""}
      <button id="trash" class="danger"${ro} title="Move to Library/.trash (T)">Move to trash</button>
      <button id="keep"${ro} title="Leave it where it is and never ask again (K)">Keep as is</button>
      <button id="skip" title="Decide later (S)">Skip</button>
      <span class="sp"></span>
      <button id="reveal" title="Show in Finder / Explorer (F)">Show in folder</button>
      ${fileish ? `<button id="open" title="Open in a new tab (O)">Open</button>` : ""}
    </div>
    <div class="muted" style="margin-top:8px">Keys: <kbd>1</kbd>–<kbd>4</kbd> link suggestion · <kbd>N</kbd> new entry · <kbd>T</kbd> trash · <kbd>K</kbd> keep · <kbd>S</kbd> skip · <kbd>←</kbd><kbd>→</kbd> move</div>`}
    <div class="msg" id="msg"></div>`}`;
  $("#prev").onclick = () => go(cur - 1);
  $("#next").onclick = () => go(cur + 1);
  if (isDone(it.path) || s === "waiting") return;
  if (it.kind === "multipdf") { $("#skip").onclick = () => decide("skipped", "Skipped."); return; }
  if (it.kind === "badname") {
    $("#rename").onclick = () => act("rename");
    $("#keep").onclick = () => act("keep");
    $("#skip").onclick = () => decide("skipped", "Skipped.");
    $("#reveal").onclick = () => apiPost("cleanup/reveal", { path: it.dir + "/" + it.renames[0].from }).catch((e) => msg(e.message, true));
    return;
  }
  $("#npcat")?.addEventListener("change", (e) => { noPdfCat = e.target.value; renderCur(); });
  $("#trash").onclick = () => act("trash");
  $("#keep").onclick = () => act("keep");
  $("#skip").onclick = () => decide("skipped", "Skipped.");
  $("#reveal").onclick = () => apiPost("cleanup/reveal", { path: it.path }).catch((e) => msg(e.message, true));
  $("#open") && ($("#open").onclick = () => chrome.tabs.create({ url: fileUrl(it.path) }));
  $("#newentry") && ($("#newentry").onclick = newEntry);
  $("#q")?.addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(search, 200); });
}

async function search() {
  const it = items[cur], q = $("#q").value.trim();
  if (!q) return ($("#qres").innerHTML = "");
  const res = await api("search?q=" + encodeURIComponent(q)).catch(() => []);
  $("#qres").innerHTML = res.slice(0, 8).map((v) => suggRow(it, { key: v.key, category: v.category, title: v.title, year: v.year, has_pdf: !!v.pdf, pdf: v.pdf }, false)).join("")
    || '<div class="muted" style="margin-top:6px">No entry matches.</div>';
}

// an entry that just got a PDF: other suggestions of it now offer "Replace PDF"
function refreshPdf(v) {
  for (const it of items) for (const x of it.suggestions || []) if (x.key === v.key) { x.has_pdf = !!v.pdf; x.pdf = v.pdf; }
}

function msg(text, bad) { const m = $("#msg"); if (m) { m.className = "msg " + (bad ? "bad" : "good"); m.textContent = text; } }

function go(i) {
  if (!items.length) return;
  noPdfCat = null;
  cur = (i + items.length) % items.length;
  renderList(); renderCur();
}

function decide(s, text) {
  const it = items[cur];
  state[it.path] = s; note[it.path] = text;
  summary(summary.kept);
  const n = nextOpen(cur);
  if (n >= 0) cur = n;
  renderList(); renderCur();
}

async function act(what, key, replace) {
  const it = items[cur];
  try {
    if (what === "link") {
      if (replace && !confirm(`Replace the PDF of ${key} with “${it.name}”?\nThe current PDF goes to Library/.trash.`)) return;
      const v = await apiPost("cleanup/link", { path: it.path, key, replace_pdf: !!replace });
      refreshPdf(v);
      decide("linked", `Linked to ${v.key} (${v.category}).`);
    } else if (what === "rename") {
      await apiPost("entry/fix-names", { key: it.key });
      decide("renamed", `Renamed ${it.renames.length} file${it.renames.length === 1 ? "" : "s"} of ${it.key}.`);
    } else if (what === "keeppdf") {
      if (!confirm(`Keep “${key}” as the only PDF of ${it.key}?\nThe other ${it.pdfs.length - 1} go to Library/.trash.`)) return;
      await apiPost("cleanup/keep-pdf", { key: it.key, file: key });
      decide("fixed", `${it.key} now has one PDF: ${key}.`);
    } else if (what === "trash") {
      if (it.kind === "folder" && !confirm(`Move the folder “${it.name}” (${it.count} files) to Library/.trash?`)) return;
      const r = await apiPost("cleanup/trash", { path: it.path });
      decide("trashed", `Moved to ${r.trash}.`);
    } else if (what === "keep") {
      const r = await apiPost("cleanup/keep", { path: it.path, keep: true });
      summary.kept = r.kept.length;
      decide("kept", it.kind === "badname" ? "Name kept. It won't be listed again (see “Kept items” to undo)." : "Kept as is. It won't be listed again (see “Kept items” to undo).");
    }
  } catch (e) { msg(e.message, true); }
}

async function newEntry() {
  const it = items[cur];
  try {
    const { id } = await apiPost("cleanup/to-tmp", { path: it.path });
    const title = it.name.replace(/\.pdf$/i, "").replace(/^\S+-\d{4}-\S+\s*/, "");
    const q = new URLSearchParams({ tmp: id, cleanup: it.path, title, ...(it.category ? { category: it.category } : {}) });
    await chrome.tabs.create({ url: base + "/new?" + q.toString() });
    decide("waiting", "Opened in a new tab. Once you save it there (or link it to an entry), this file goes to .trash.");
  } catch (e) { msg(e.message, true); }
}

document.addEventListener("click", async (e) => {
  const row = e.target.closest(".row");
  if (row) return go(+row.dataset.i);
  const kp = e.target.closest("[data-keeppdf]");
  if (kp) return act("keeppdf", kp.dataset.keeppdf);
  const rv = e.target.closest("[data-reveal]");
  if (rv) return apiPost("cleanup/reveal", { path: rv.dataset.reveal }).catch((err) => msg(err.message, true));
  const all = e.target.closest("[data-linkall]");
  if (all) return linkAll(all.dataset.linkall);
  const b = e.target.closest("[data-link]");
  if (b) return act("link", b.dataset.link, !!b.dataset.replace);
  const u = e.target.closest("[data-unkeep]");
  if (u) {
    try { const r = await apiPost("cleanup/keep", { path: u.dataset.unkeep, keep: false }); summary.kept = r.kept.length; await scan(); $("#keptbox").open = true; loadKept(); }
    catch (err) { alert(err.message); }
  }
});

document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.matches("input, textarea")) return;
  const it = items[cur];
  if (!it) return;
  const k = e.key.toLowerCase();
  if (k === "arrowleft") return go(cur - 1);
  if (k === "arrowright") return go(cur + 1);
  if (isDone(it.path) || state[it.path] === "waiting") return;
  if (it.kind === "badname") {
    if (k === "r" && writable) act("rename");
    else if (k === "k" && writable) act("keep");
    else if (k === "s") decide("skipped", "Skipped.");
    else if (k === "f") $("#reveal")?.click();
    return;
  }
  if (it.kind === "multipdf") {
    const f = it.pdfs[+k - 1];
    if (/^[1-9]$/.test(k) && f?.exists && writable) act("keeppdf", f.file);
    else if (k === "s") decide("skipped", "Skipped.");
    return;
  }
  const sugg = it.suggestions || [];
  if (/^[1-4]$/.test(k) && sugg[+k - 1] && writable) {
    const x = sugg[+k - 1];
    return act("link", x.key, it.kind === "pdf" && x.has_pdf);
  }
  if (!writable && "ntk".includes(k)) return;
  if (k === "n" && it.kind === "pdf") newEntry();
  else if (k === "t") act("trash");
  else if (k === "k") act("keep");
  else if (k === "s") decide("skipped", "Skipped.");
  else if (k === "f") $("#reveal")?.click();
  else if (k === "o") $("#open")?.click();
  else if (k === "/") { e.preventDefault(); $("#q")?.focus(); }
});

// coming back from a new-entry tab (or Finder): rescan, staying on the same item
document.addEventListener("visibilitychange", () => { if (!document.hidden) scan(true); });
$("#rescan").onclick = () => scan(true);

(async () => { base = await serverUrl(); scan(false); })();

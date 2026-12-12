// Library clean up: every kind of problem on the left, its items on the right, each with what fixes it.
// Two sources: api("cleanup") (what under Library/ no bib links, entries with several PDFs, files not named
// after their entry; "Keep" hides an item for good) and api("health") (problems inside the bibs).
// Most kinds list every item with its buttons. "Files not linked" and "several PDFs" go one item at a time:
// each item is a row, the current one opens below it with a preview, suggestions and keyboard keys.
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const ODD = /[✅ ​﻿ ]/g;
const ODD_NAME = { "✅": "✅", " ": "narrow no-break space", "​": "zero-width space", "﻿": "BOM", " ": "no-break space" };
const KIND = { pdf: "PDF", image: "IMG", folder: "DIR", bib: "BIB", other: "FILE", multipdf: "2+PDF" };
const STATE = { renamed: "renamed", fixed: "fixed", linked: "linked", new: "new entry", trashed: "trashed", kept: "kept", skipped: "skipped", waiting: "in new tab" };
const FILE_KINDS = new Set(["pdf", "image", "folder", "bib", "other"]);

let base = "", writable = true, curType = null;
let report = {};        // api("health")
let items = [];         // api("cleanup") items, plus those handled in this session (kept greyed)
let state = {};         // item id -> one of STATE; cleanup items by path, the others by "<type>:<index>"
let note = {};          // item id -> what was done
let cur = {};           // step kind -> path of the open item
let noPdf = [];         // entries without a PDF: the fallback list for a file no suggestion fits
let noPdfCat = null;    // category shown in that list ("" = all)
let searchTimer = null, typing = null;
let onlineBad = [];     // DOIs doi.org does not know (from "Check online"), besides the report's bad_dois
let onlineMsg = "";     // what the last online check found

const fileUrl = (rel) => base + "/files/" + rel.split("/").map(encodeURIComponent).join("/");
const fmtSize = (n) => n < 1024 ? `${n} B` : n < 1 << 20 ? `${(n / 1024).toFixed(0)} KB` : `${(n / (1 << 20)).toFixed(1)} MB`;
const fmtDate = (t) => new Date(t * 1000).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });

// ------------------------------------------------------------------ the kinds of problems and their fixes
// list: the items (default: the health report's); item: one item's HTML (list kinds); step: one at a time
const TYPES = [
  { id: "files", label: "Files not linked from a bib", desc: "Stray PDFs, images, other files and folders under Library/.",
    fix: "One at a time: <b>link</b> it to an entry (best guess first, or search), make a <b>new entry</b> from a PDF, <b>move to trash</b>, or <b>keep</b> it as is. Keys: <kbd>1</kbd>–<kbd>4</kbd> link · <kbd>N</kbd> new entry · <kbd>T</kbd> trash · <kbd>K</kbd> keep · <kbd>S</kbd> skip · <kbd>←</kbd><kbd>→</kbd> move.",
    list: () => items.filter((it) => FILE_KINDS.has(it.kind)), step: true,
    bulk: () => { const n = (report.unlinked_files || []).filter((x) => x.key).length;
      return n ? [[`Link the ${n} named after a key`, linkNamed]] : []; } },
  { id: "multipdf", label: "Entries with more than one PDF", desc: "An entry has exactly one PDF.",
    fix: "Compare them side by side and <b>keep one</b>: the others go to <code>.trash</code>. Keys: <kbd>1</kbd>–<kbd>9</kbd> keep that PDF · <kbd>S</kbd> skip · <kbd>←</kbd><kbd>→</kbd> move.",
    list: () => items.filter((it) => it.kind === "multipdf"), step: true },
  { id: "badname", label: "File names not strict", desc: "Not “<key> <Title>.pdf” / “<key> <Title> N.jpg”.",
    fix: "<b>Rename</b> the files (images become JPEG), or <b>keep the names</b> (never asked again). Fix a wrong title first in the gallery's Edit.",
    // the cleanup scan honours "Keep names", the health report honours the Temp rule: an entry must be in both
    list: () => { const keys = new Set((report.bad_names || []).map((x) => x.key));
      return items.filter((it) => it.kind === "badname" && keys.has(it.key)); },
    item: namesItem,
    bulk: (open) => [[`Rename all ${open.length}`, () => fixAll("badname", (x) => apiPost("entry/fix-names", { key: x.key }), (x) => `Renamed ${x.renames.length} file(s).`)]] },
  { id: "bad_paths", label: "File paths not next to the bib", desc: "A linked file must be a plain name, in the same folder as its category's bib.",
    fix: "<b>Move it next to the bib</b> (from a subfolder or from anywhere on disk) and link it by name, or <b>unlink</b> it.",
    item: badPathItem,
    bulk: (open) => { const ok = open.filter((x) => x.found && !x.taken);
      return ok.length ? [[`Move all ${ok.length}`, () => fixAll("bad_paths", (x) => apiPost("health/flatten-path", { key: x.key, file: x.file }), () => "Moved next to the bib.", (x) => x.found && !x.taken)]] : []; } },
  { id: "missing_files", label: "Linked files missing on disk", desc: "The bib links a file that is not in the folder.",
    fix: "<b>Restore</b> it from <code>.trash</code> when a copy is there, <b>choose the file</b> again, or <b>unlink</b> it from the entry.",
    item: missingItem },
  { id: "duplicate_keys", label: "Duplicate keys", desc: "The same key in two categories.",
    fix: "<b>Give the second one a new key</b> (the next free <code>-2</code>, <code>-3</code> … is suggested). Its files are renamed with it.",
    item: dupItem },
  { id: "bad_keys", label: "Keys not Author-Year-Theme", desc: "Keys like “smith2020learning”.",
    fix: "<b>Rename the key</b> to <code>Author-Year-Theme</code>: author and year are read from the entry, pick a theme. Its files are renamed with it.",
    item: keyItem },
  { id: "odd_chars", label: "Odd invisible characters", desc: "No-break / zero-width spaces, BOM, ✅ in a field.",
    fix: "<b>Clean</b> the field: no-break spaces become plain spaces, the rest is removed.",
    item: oddItem, bulk: (open) => [[`Clean all ${open.length}`, () => fixAll("odd_chars", (x) => apiPost("health/odd-chars", { key: x.key, field: x.field }), () => "Cleaned.")]] },
  { id: "bad_dois", label: "DOIs not valid", desc: "Extra text around the DOI (a doi.org link, “.org/”, “doi:”), no DOI at all, or a DOI doi.org does not know.",
    get fix() {
      return "<b>Use the cleaned DOI</b> (or type the right one), <b>pick one found by the title</b> (Crossref and OpenAlex, searched by itself when the field has no usable DOI), or <b>remove</b> the field. <b>Check online</b> asks doi.org about every DOI, which takes a while."
        + `<div class="bulk"><button id="checkdois" class="ro">Check every DOI online</button> <span class="muted">${esc(onlineMsg)}</span></div>`;
    },
    list: () => { const keys = new Set((report.bad_dois || []).map((x) => x.key));
      return [...(report.bad_dois || []), ...onlineBad.filter((x) => !keys.has(x.key))]; },
    key: (x) => `h:bad_dois:${x.key}`,
    item: doiItem,
    bulk: (open) => {
      const n = open.filter((x) => x.fixed && x.value != null).length;
      const sure = open.filter((x) => bestMatch(x)).length, unsearched = open.filter((x) => !doiCands[x.key]).length;
      return [
        ...(n ? [[`Use the cleaned DOI for all ${n}`, () => fixAll("bad_dois", (x) => apiPost("health/doi", { key: x.key, doi: x.fixed }), (x) => `DOI now ${x.fixed}.`, (x) => !!x.fixed && x.value != null)]] : []),
        ...(unsearched ? [[`Search all ${unsearched} by title`, () => searchDois(open.filter((x) => !doiCands[x.key]))]] : []),
        ...(sure ? [[`Use the title match for all ${sure}`, () => fixAll("bad_dois", (x) => apiPost("health/doi", { key: x.key, doi: bestMatch(x).doi }), (x) => `DOI now ${bestMatch(x).doi} (found by the title).`, (x) => !!bestMatch(x))]] : []),
      ];
    } },
  { id: "no_abstract", label: "Entries without an abstract", desc: "No abstract field. Looked up by DOI (Crossref, OpenAlex, Semantic Scholar); not found → N/A.",
    get fix() {
      return "<b>Find</b> the abstract by the entry's DOI (or arXiv id). When no source has it, or the entry has no DOI, the field is set to <code>N/A</code> so it is not asked again; "
        + "<b>N/A</b> marks it by hand. Closed publishers (Elsevier, Nature …) often give none."
        + `<div id="absmsg" class="muted" style="margin-top:6px">${esc(absMsg)}</div>`;
    },
    key: (x) => `h:no_abstract:${x.key}`,
    item: absItem,
    bulk: (open) => [[`Find abstracts for all ${open.length}`, () => findAbstracts(open)]] },
  { id: "empty_categories", label: "Empty categories", desc: "No entries in the bib, no file besides it (Temp is kept).",
    fix: "<b>Delete</b> the category: its folder moves to <code>.trash</code>, so it can be restored.",
    item: emptyCatItem,
    bulk: (open) => [[`Delete all ${open.length}`, () => fixAll("empty_categories", (x) => apiPost("category/delete-empty", { category: x.category }), () => "Deleted.")]] },
  // not a problem: a list to manage (not counted in the totals or the toolbar badge)
  { id: "manual_complete", manage: true, label: "Marked complete by hand", desc: "Entries marked “no PDF needed”.",
    fix: "<b>Undo</b> one to make it automatic again: it is complete only with a PDF and at least one screenshot or note.",
    item: manualItem },
];
// key(x, i): an item's identity in `state`: a cleanup item by its path, a health item by "h:<kind>:<index>"
for (const t of TYPES) {
  const fromCleanup = !!t.list;
  t.list ||= () => report[t.id] || [];
  t.key ||= fromCleanup ? (x) => x.path : (x, i) => `h:${t.id}:${i}`;
}
const T = (id) => TYPES.find((t) => t.id === id);
const isDone = (id) => state[id] && state[id] !== "skipped";
const openItems = (t) => t.list().filter((x, i) => !isDone(t.key(x, i)) && state[t.key(x, i)] !== "waiting");
const problems = (t) => (t.manage ? 0 : openItems(t).length);  // a "manage" kind is not a problem

// ------------------------------------------------------------------ loading
async function load(keepType = true) {
  let c;
  try { [report, c] = await Promise.all([api("health"), api("cleanup")]); }
  catch (e) { $("#summary").innerHTML = `<span class="bad">Service not reachable: ${esc(e.message)}</span>`; return; }
  writable = c.writable;
  noPdf = await api("no-pdf").catch(() => []);
  try {  // the Rules switches: stored in the service's settings, so both machines check alike
    const st = await api("settings");
    document.querySelectorAll("[data-rule]").forEach((el) => { el.checked = !!st[el.dataset.rule]; el.disabled = !writable; });
  } catch {}
  $("#banner").textContent = writable ? "" : "Read-only: the other machine holds the writer lock, so nothing can be fixed here. Take over in Tools if that machine is off.";

  // cleanup items handled in this session stay listed (greyed); a "new entry" tab that finished removes its file
  const fresh = new Map(c.items.map((it) => [it.path, it]));
  const old = items.filter((it) => !fresh.has(it.path) && state[it.path]);
  for (const it of old) if (state[it.path] === "waiting") { state[it.path] = "new"; note[it.path] = "Saved as a new entry; the original went to .trash."; }
  for (const it of items) if (fresh.has(it.path) && state[it.path] && state[it.path] !== "skipped" && state[it.path] !== "waiting") delete state[it.path];
  onlineBad = onlineBad.filter((x) => !isDone(`h:bad_dois:${x.key}`));  // fixed ones are not checked again until asked
  for (const k of Object.keys(state)) if (k.startsWith("h:")) { delete state[k]; delete note[k]; }  // health items: checked afresh
  // by folder, then by paper: "<stem>.pdf" before its images "<stem>.jpg", "<stem>2.jpg"
  const group = (it) => it.dir + "/" + it.name.replace(/\s*\d*\.[^.]*$/, "");
  const cmp = (a, b) => a.localeCompare(b, undefined, { sensitivity: "base", numeric: true });
  items = [...c.items, ...old].sort((a, b) => cmp(group(a), group(b)) || (b.kind === "pdf") - (a.kind === "pdf") || cmp(a.name, b.name));
  for (const id of ["files", "multipdf"]) {
    const list = T(id).list();
    if (!list.some((it) => it.path === cur[id])) cur[id] = (list.find((it) => !state[it.path]) || list[0])?.path;
  }
  if (!keepType || !curType) curType = (TYPES.find((t) => problems(t)) || TYPES[0]).id;
  renderTypes(); renderMain();
}

function renderTypes() {
  const total = TYPES.reduce((n, t) => n + problems(t), 0);
  const kinds = TYPES.filter((t) => problems(t)).length;
  $("#summary").innerHTML = total ? `<b>${total}</b> item${total === 1 ? "" : "s"} to clean up in ${kinds} kind${kinds === 1 ? "" : "s"}` : '<span class="good">All clean</span>';
  $("#types").innerHTML = TYPES.map((t) => {
    const n = openItems(t).length;
    return `${t.manage && !TYPES[TYPES.indexOf(t) - 1]?.manage ? '<div class="manage-h">Manage</div>' : ""}<button class="type${t.id === curType ? " cur" : ""}${t.manage ? " manage" : ""}" data-type="${t.id}">
      <div class="top"><span>${esc(t.label)}</span><span class="n${n ? "" : " zero"}">${t.manage ? n : n || "✓"}</span></div>
      <div class="d">${esc(t.desc)}</div></button>`;
  }).join("");
}

function renderMain(scroll) {
  const t = T(curType), list = t.list(), left = openItems(t);
  const bulk = t.bulk && left.length ? t.bulk(left) : [];
  let html = `<h2>${esc(t.label)} <span class="muted">(${left.length} open${list.length !== left.length ? `, ${list.length - left.length} handled` : ""})</span></h2>
    <div class="fix">${t.fix}
      ${bulk.length ? `<div class="bulk" data-bulkbox>${bulk.map(([label], i) => `<button data-bulk="${i}"${!writable || bulk[i][2] ? " disabled" : ""}>${esc(label)}</button>`).join("")}</div>` : ""}</div>`;
  if (!list.length) html += '<div class="empty">✓ Nothing to fix here</div>';
  else if (t.step) html += stepRows(t, list);
  else html += list.map((x, i) => `<div class="item${isDone(t.key(x, i)) ? " done" : ""}" data-i="${i}">${t.item(x, i)}
      <div class="res">${isDone(t.key(x, i)) ? `<span class="good">✓ ${esc(note[t.key(x, i)])}</span>` : ""}</div></div>`).join("");
  $("#main").innerHTML = html;
  $("#main").querySelectorAll("[data-bulk]").forEach((b) => (b.onclick = () => run(b, bulk[+b.dataset.bulk][1])));
  if (!t.step) {
    $("#main").querySelectorAll(".item").forEach((el) => {
      if (!writable || el.classList.contains("done")) el.querySelectorAll("button:not(.ro), input").forEach((b) => (b.disabled = true));
    });
    if (t.id === "bad_keys" || t.id === "duplicate_keys") $("#main").querySelectorAll(".item").forEach((el) => suggest(el));
    if (t.id === "bad_dois") searchDois(left.filter((x) => !doiCands[x.key] && (!x.fixed || x.registered === false)));
  } else {
    $("#npcat")?.addEventListener("change", (e) => { noPdfCat = e.target.value; renderMain(); });
    $("#q")?.addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(search, 200); });
    if (scroll) $("#main .srow.cur")?.scrollIntoView({ block: "start", behavior: "smooth" });
  }
}

// ------------------------------------------------------------------ list kinds: one item each
const head = (x) => `<div class="h"><span class="k">${esc(x.key)}</span><span class="muted">${esc(x.category)}</span>
  <a href="#" data-goto="${esc(x.key)}" class="muted">open in gallery</a></div><div class="t">${esc(x.title)}</div>`;

function missingItem(x) {
  const pdf = /\.pdf$/i.test(x.file);
  return head(x) + `<div class="f">${esc(x.file)}</div>
    <div class="acts">
      ${x.trash ? `<button class="primary" data-act="restore" title="${esc(x.trash)}">Restore from .trash</button>` : ""}
      <button data-act="choose" data-accept="${pdf ? ".pdf" : "image/*"}">Choose ${pdf ? "the PDF" : "the image"}…</button>
      <button class="danger" data-act="unlink">Unlink from the entry</button>
      ${x.trash ? "" : '<span class="muted">No copy in .trash.</span>'}</div>`;
}

function badPathItem(x) {
  const why = !x.found ? '<span class="muted">Not on disk.</span>'
    : x.taken ? `<span class="muted">A different ${esc(x.name)} is already in ${esc(x.category)}.</span>` : "";
  return head(x) + `<div class="f">${esc(x.file)}</div>
    <div class="acts">
      ${x.found && !x.taken ? `<button class="primary" data-act="flatten">Move next to the bib as “${esc(x.name)}”</button>` : ""}
      <button class="danger" data-act="unlink">Unlink from the entry</button> ${why}</div>`;
}

function keyRow(author, year, theme, cat) {
  return `<div class="keyrow">Author <input type="text" data-k="author" value="${esc(author)}">
    Year <input type="text" data-k="year" value="${esc(year)}" style="width:60px">
    Theme <input type="text" data-k="theme" value="${esc(theme)}">
    → <span class="nk">…</span><button class="primary" data-act="rekey" data-cat="${esc(cat)}" disabled>Rename key</button></div>`;
}
function keyItem(x) { return head(x) + keyRow(x.author, x.year, x.theme === "Temp" && x.category !== "Temp" ? "" : x.theme, x.category); }
function dupItem(x) {
  const m = x.key.match(/^(.*?)-(\d{4})-(.*?)(-\d+)?$/) || [];
  return head(x) + `<div class="muted" style="margin-top:4px">In ${x.categories.map(esc).join(" and ")}. Rename the one in <b>${esc(x.categories[1])}</b>:</div>`
    + keyRow(m[1] || "", m[2] || "", m[3] || "", x.categories[1]);
}

function namesItem(x) {
  return head(x) + x.renames.map((m) => `<div class="mv"><span>${esc(m.from)}</span> → <b>${esc(m.to)}</b>${m.convert ? ' <span class="muted">(to JPEG)</span>' : ""}</div>`).join("")
    + `<div class="acts"><button class="primary" data-act="rename">Rename ${x.renames.length} file${x.renames.length === 1 ? "" : "s"}</button>
       <button data-act="keepnames" title="Keep these names and never ask again">Keep names</button>
       <button class="ro" data-act="revealname">Show in folder</button></div>`;
}

function oddItem(x) {
  const shown = esc(x.value).replace(ODD, (c) => `<mark title="${ODD_NAME[c]}">${c === "✅" ? c : "␣"}</mark>`);
  return head(x) + `<div class="f">${esc(x.field)} = ${shown}</div>
    <div class="acts"><button class="primary" data-act="odd">Clean ${esc(x.field)}</button></div>`;
}

function doiItem(x) {
  const online = x.value == null;  // from the online check: the DOI is well formed, doi.org does not know it
  const why = online ? (x.registered === false ? '<span class="bad">doi.org does not know this DOI.</span>' : '<span class="muted">doi.org did not answer; try again later.</span>')
    : x.fixed ? "" : '<span class="bad">No DOI in this field.</span>';
  const q = encodeURIComponent(x.title || "");
  return head(x) + `<div class="f">doi = ${esc(online ? x.doi : x.value)} ${why}</div>
    <div class="keyrow">DOI <input type="text" data-k="doi" value="${esc(online ? x.doi : x.fixed)}" style="width:340px" placeholder="10.xxxx/…">
      <button class="primary" data-act="setdoi">Use this DOI</button>
      <a class="muted" href="https://doi.org/${esc(online ? x.doi : x.fixed)}" target="_blank" data-doilink>test on doi.org ↗</a>
      <a class="muted" href="https://search.crossref.org/search/works?q=${q}&from_ui=yes" target="_blank">crossref.org ↗</a></div>
    <div class="cands" data-cands="${esc(x.key)}">${candsHtml(x)}</div>
    <div class="acts">${doiCands[x.key] ? "" : '<button data-act="doisearch">Search by title</button>'}
      <button class="danger" data-act="rmdoi">Remove the DOI</button></div>`;
}
// DOIs found by the entry's title (health/doi-candidates): key -> {candidates} | {error} | "searching"
const doiCands = {};
const bestMatch = (x) => { const c = doiCands[x.key]?.candidates?.[0]; return c && c.match ? c : null; };
function candsHtml(x) {
  const r = doiCands[x.key];
  if (!r) return "";
  if (r === "searching") return '<div class="muted">Searching Crossref and OpenAlex by the title…</div>';
  if (r.error) return `<div class="bad">${esc(r.error)}</div>`;
  if (!r.candidates.length) return '<div class="muted">Nothing found by the title.</div>';
  return '<div class="sec">Found by the title</div>' + r.candidates.map((c, j) => `<div class="sugg${c.match && !j ? " top" : ""}">
    <div class="st"><div class="ti" title="${esc(c.title)}">${esc(c.title)}</div>
      <div class="why">${[c.author, c.year, c.venue].filter(Boolean).map(esc).join(" · ")} · <a href="https://doi.org/${esc(c.doi)}" target="_blank">${esc(c.doi)}</a></div></div>
    <span class="why" title="Title words in common${c.same_year ? ", same year" : ""}${c.same_author ? ", same first author" : ""}">${Math.round(c.score * 100)}%</span>
    <button class="${c.match && !j ? "primary" : ""}" data-act="usecand" data-doi="${esc(c.doi)}"${writable ? "" : " disabled"}>Use</button></div>`).join("");
}
async function findCands(x) {
  doiCands[x.key] = "searching"; paintCands(x);
  try { doiCands[x.key] = await apiPost("health/doi-candidates", { key: x.key }); }
  catch (e) { doiCands[x.key] = { error: e.message }; }
  paintCands(x);
}
function paintCands(x) {
  const el = document.querySelector(`[data-cands="${CSS.escape(x.key)}"]`);
  if (el) { el.innerHTML = candsHtml(x); el.closest(".item")?.querySelector('[data-act="doisearch"]')?.remove(); }
  if (curType === "bad_dois" && doiCands[x.key] !== "searching") renderBulk();
}
// three searches at a time
async function searchDois(list) {
  const todo = [...list];
  await Promise.all([0, 1, 2].map(async () => { while (todo.length) await findCands(todo.shift()); }));
}
// the bulk buttons follow what the searches found
function renderBulk() {
  const t = T(curType), left = openItems(t), bulk = t.bulk && left.length ? t.bulk(left) : [];
  let box = $("#main .fix [data-bulkbox]");
  if (!box) { box = document.createElement("div"); box.className = "bulk"; box.dataset.bulkbox = ""; $("#main .fix")?.append(box); }
  box.innerHTML = bulk.map(([label], i) => `<button data-bulk="${i}"${!writable ? " disabled" : ""}>${esc(label)}</button>`).join("");
  box.querySelectorAll("[data-bulk]").forEach((b) => (b.onclick = () => run(b, bulk[+b.dataset.bulk][1])));
}

function absItem(x) {
  return head(x) + `<div class="f">${x.doi ? `doi = ${esc(x.doi)}` : '<span class="muted">No DOI: it will be marked N/A.</span>'}</div>
    <div class="acts"><button class="primary" data-act="findabs">Find abstract</button>
      <button data-act="naabs" title="No abstract to be found: set it to N/A">Mark N/A</button></div>`;
}
let absMsg = "";  // progress / result of "Find abstracts for all"
const absNote = (r) => r.found ? `Found: ${r.abstract.slice(0, 160)}${r.abstract.length >= 160 ? "…" : ""}` : `N/A (${r.why}).`;
// several requests of a few entries each (the service looks them up 6 at a time): progress shows, and a
// backup of each bib is made by the first request only
async function findAbstracts(open) {
  // by key, in the list as it is now: the page reloads the report meanwhile (back to this tab), which renumbers it
  const at = (key) => T("no_abstract").list().findIndex((x) => x.key === key);
  let done = 0, found = 0, errors = 0;
  for (let j = 0; j < open.length; j += 12) {
    const chunk = open.slice(j, j + 12);
    absMsg = `Looking up ${done + 1}–${done + chunk.length} of ${open.length}…`; renderAbsMsg();
    try {
      const r = await apiPost("health/find-abstracts", { keys: chunk.map((x) => x.key), backup: j === 0 });
      for (const x of r.results) {
        const i = at(x.key);
        if (i < 0) continue;
        if (x.error) { errors++; failed(i, x.error); continue; }
        if (x.found) found++;
        fixed(i, absNote(x));
      }
    } catch (e) { errors += chunk.length; chunk.forEach((x) => failed(at(x.key), e)); }
    done += chunk.length;
  }
  absMsg = `Done: ${found} found, ${done - found - errors} marked N/A` + (errors ? `, ${errors} not answered (try again later)` : "") + ".";
  await load(true);  // the counts from the library itself
  renderAbsMsg();
}
function renderAbsMsg() { const el = $("#absmsg"); if (el) el.textContent = absMsg; }

async function checkDois(btn) {
  btn.disabled = true; btn.textContent = "Checking with doi.org…";
  try {
    const r = await api("health/dois-online");
    onlineBad = r.bad;
    const unknown = r.bad.filter((x) => x.registered === false).length, silent = r.bad.length - unknown;
    onlineMsg = `Checked ${r.checked} DOIs: ${unknown ? `${unknown} unknown to doi.org` : "doi.org knows them all"}`
      + (silent ? `, ${silent} not answered` : "") + ".";
  } catch (e) { onlineMsg = "Check failed: " + e.message; }
  renderTypes(); renderMain();
}

function emptyCatItem(x) {
  return `<div class="h"><span class="k">${esc(x.category)}</span><span class="muted">${esc(x.bib)} only</span></div>
    <div class="acts"><button class="primary" data-act="delcat">Delete ${esc(x.category)}</button></div>`;
}

function manualItem(x) {
  return head(x) + `<div class="acts">
    <span class="muted">${x.pdf ? "Has a PDF" : "No PDF"}</span>
    <button class="primary" data-act="undocomplete" title="Make it automatic again: complete only with a PDF and a screenshot or note">Undo “complete”</button></div>`;
}

// a fix ran for item i of the current kind: grey it out with its result
function fixed(i, text, s = "fixed") {
  const t = T(curType), x = t.list()[i], id = t.key(x, i);
  state[id] = s; note[id] = text;
  const el = $(`#main .item[data-i="${i}"]`);
  if (el) {
    el.classList.add("done");
    el.querySelectorAll("button, input").forEach((b) => (b.disabled = true));
    $(".res", el).innerHTML = `<span class="good">✓ ${esc(text)}</span>`;
  }
  renderTypes();
  const h = $("#main h2 .muted"), all = t.list().length, l = openItems(t).length;
  if (h) h.textContent = `(${l} open, ${all - l} handled)`;
}
function failed(i, e) {
  const el = $(`#main .item[data-i="${i}"] .res`);
  if (el) el.innerHTML = `<span class="bad">${esc(e.message || e)}</span>`;
}
async function run(btn, fn) {
  const old = btn.textContent;
  btn.disabled = true; btn.textContent = "Working…";
  try { await fn(); } finally { if (document.contains(btn)) { btn.textContent = old; btn.disabled = false; } }
}
async function fixAll(type, call, text, only = () => true) {  // only(x): the items a bulk fix may touch
  const t = T(type), list = t.list();
  for (let i = 0; i < list.length; i++) {
    if (isDone(t.key(list[i], i)) || !only(list[i])) continue;
    try { await call(list[i]); fixed(i, text(list[i])); } catch (e) { failed(i, e); }
  }
}

async function act(i, what, btn) {
  const x = T(curType).list()[i];
  try {
    if (what === "restore") {
      await apiPost("health/restore", { key: x.key, file: x.file, trash: x.trash });
      fixed(i, "Restored from .trash.");
    } else if (what === "flatten") {
      await apiPost("health/flatten-path", { key: x.key, file: x.file });
      fixed(i, `Moved next to the bib as “${x.name}”.`);
    } else if (what === "unlink") {
      if (!confirm(`Unlink “${x.file}” from ${x.key}?`)) return;
      await apiPost("entry/remove-file", { key: x.key, file: x.file });
      fixed(i, "Unlinked.");
    } else if (what === "choose") {
      const f = await pickFile(btn.dataset.accept);
      if (f) await upload(i, x, f);
    } else if (what === "rekey") {
      const nk = $(".nk", btn.closest(".item")).textContent;
      const v = await apiPost("health/rekey", { category: btn.dataset.cat, key: x.key, new_key: nk });
      fixed(i, `Now ${v.key}.`);
    } else if (what === "rename") {
      await apiPost("entry/fix-names", { key: x.key });
      fixed(i, `Renamed ${x.renames.length} file(s).`, "renamed");
    } else if (what === "keepnames") {
      await apiPost("cleanup/keep", { path: x.path, keep: true });
      fixed(i, "Names kept. Not listed again (see “Kept items” to undo).", "kept");
    } else if (what === "revealname") {
      await apiPost("cleanup/reveal", { path: x.dir + "/" + x.renames[0].from });
    } else if (what === "odd") {
      await apiPost("health/odd-chars", { key: x.key, field: x.field });
      fixed(i, "Cleaned.");
    } else if (what === "setdoi") {
      const doi = $('input[data-k="doi"]', btn.closest(".item")).value.trim();
      if (!doi) throw new Error("Type a DOI (10.xxxx/…), or use Remove the DOI.");
      await apiPost("health/doi", { key: x.key, doi });
      fixed(i, `DOI now ${doi}.`);
    } else if (what === "doisearch") {
      await findCands(x);
    } else if (what === "usecand") {
      await apiPost("health/doi", { key: x.key, doi: btn.dataset.doi });
      fixed(i, `DOI now ${btn.dataset.doi} (found by the title).`);
    } else if (what === "rmdoi") {
      if (!confirm(`Remove the DOI from ${x.key}?`)) return;
      await apiPost("health/doi", { key: x.key, doi: "" });
      fixed(i, "DOI removed.");
    } else if (what === "findabs") {
      const r = (await apiPost("health/find-abstracts", { keys: [x.key] })).results[0];
      if (!r) throw new Error("It has an abstract already.");
      if (r.error) throw new Error(r.error);
      fixed(i, absNote(r));
    } else if (what === "naabs") {
      await apiPost("health/abstract", { key: x.key, abstract: "N/A" });
      fixed(i, "Marked N/A.");
    } else if (what === "delcat") {
      await apiPost("category/delete-empty", { category: x.category });
      fixed(i, "Deleted. Its folder is in .trash.");
    } else if (what === "undocomplete") {
      await apiPost("entry/complete", { key: x.key, complete: false });
      fixed(i, x.pdf ? "Back to automatic." : "Back to automatic: it needs a PDF again.", "undone");
    }
  } catch (e) { failed(i, e); }
}

function pickFile(accept) {
  return new Promise((res) => {
    const inp = document.createElement("input");
    inp.type = "file"; inp.accept = accept || "";
    inp.onchange = () => res(inp.files[0] || null);
    inp.click();
  });
}

// a PDF becomes the entry's PDF (named '<key> <Title>.pdf'); a missing image is written under its linked name
async function upload(i, x, file) {
  const isPdf = /\.pdf$/i.test(file.name);
  let url;
  if (curType === "missing_files" && !/\.pdf$/i.test(x.file)) {
    if (isPdf) throw new Error("Choose an image for this file.");
    url = `entry/replace-image?key=${encodeURIComponent(x.key)}&file=${encodeURIComponent(x.file)}`;
  } else {
    if (!isPdf) throw new Error("Choose a PDF.");
    url = `entry/attach?key=${encodeURIComponent(x.key)}&filename=${encodeURIComponent(file.name)}`;
  }
  const v = await api(url, { method: "POST", body: file });
  fixed(i, isPdf ? `PDF saved as ${v.pdf}.` : `Saved ${x.file}.`);
}

// live key from author / year / theme (the next free one)
async function suggest(el) {
  const get = (k) => $(`input[data-k="${k}"]`, el)?.value.trim() || "";
  const btn = $("[data-act=rekey]", el), out = $(".nk", el);
  if (!btn || el.classList.contains("done")) return;
  const a = get("author"), y = get("year"), t = get("theme");
  if (!a || !/^\d{4}$/.test(y) || !t) { out.textContent = "fill in author, year (4 digits) and theme"; btn.disabled = true; return; }
  const r = await api(`suggest-key?author=${encodeURIComponent(a)}&year=${encodeURIComponent(y)}&theme=${encodeURIComponent(t)}`).catch(() => null);
  out.textContent = r?.key || "…";
  btn.disabled = !r?.key || !writable;
}

// files in a category folder named "<key> …": link them all at once, then check again
async function linkNamed() {
  const r = await apiPost("health/link", {});
  alert(`Linked ${r.linked} file(s).`);
  await load(true);
}

// ------------------------------------------------------------------ step kinds: one item at a time
function stepRows(t, list) {
  let html = "", dir = null;
  for (const it of list) {
    if (t.id === "files" && it.dir !== dir) { dir = it.dir; html += `<div class="grp">${esc(dir || "Library (top level)")}</div>`; }
    const s = state[it.path], here = it.path === cur[t.id];
    html += `<div class="srow${here ? " cur" : ""}${isDone(it.path) ? " done" : ""}" data-path="${esc(it.path)}" title="${esc(it.path)}">
      <span class="kind ${it.kind}">${KIND[it.kind]}</span><span class="nm">${esc(it.name)}${it.kind === "multipdf" ? ` <span class="muted">· ${esc(it.category)}</span>` : ""}</span>${s ? `<span class="badge ${s}">${STATE[s]}</span>` : ""}</div>`;
    if (here) html += `<div class="step">${stepDetail(t, list, it)}</div>`;
  }
  return html;
}

function stepDetail(t, list, it) {
  const s = state[it.path], ro = writable ? "" : " disabled";
  const pos = list.indexOf(it) + 1, allDone = !list.some((x) => !state[x.path]);
  const nav = `<div class="nav"><button data-do="prev" title="Previous (←)">←</button><button data-do="next" title="Next (→)">→</button>
    <span class="pos">${pos} of ${list.length}${allDone ? " · <span class=good>all handled</span>" : ""}</span></div>`;
  const result = `<div class="msg good">${esc(note[it.path] || STATE[s] || "")}</div>`;
  if (it.kind === "multipdf") {
    return nav + `<div class="fname">${esc(it.key)}</div><div class="muted">${esc(it.title)}</div>`
      + (isDone(it.path) ? result : multiBlock(it) + `<div class="acts"><button data-do="skip" title="Decide later (S)">Skip</button></div>`)
      + '<div class="msg" id="msg"></div>';
  }
  const fileish = it.kind !== "folder";
  const strong = (it.suggestions || []).some((x) => x.score >= 2.5);
  return nav + `<div class="path">${esc(it.dir || "Library")}/</div><div class="fname">${esc(it.name)}</div>
    <div class="muted">${{ pdf: "PDF", image: "Image", folder: "Folder", bib: "BibTeX file (not the category bib)", other: "File" }[it.kind]}
      · ${fmtSize(it.size)} · modified ${fmtDate(it.mtime)}${it.category ? "" : " · outside every category folder"}</div>`
    + (isDone(it.path) || s === "waiting" ? result : `
    <div class="preview">${preview(it)}</div>
    ${fileish ? `
      <div class="sec">Link to an entry</div>
      ${(it.suggestions || []).map((x, i) => suggRow(it, x, i === 0)).join("") || '<div class="muted">No entry looks like it. Search below, or make a new entry.</div>'}
      <input id="q" placeholder="Search all entries (key, title, author…)" autocomplete="off" style="margin-top:6px">
      <div id="qres"></div>
      ${strong ? "" : noPdfBlock(it)}` : ""}
    <div class="acts">
      ${it.kind === "pdf" ? `<button data-do="newentry"${ro} title="Open the new-entry page with this PDF (N)">＋ New entry from this PDF</button>` : ""}
      <button data-do="trash" class="danger"${ro} title="Move to Library/.trash (T)">Move to trash</button>
      <button data-do="keep"${ro} title="Leave it where it is and never ask again (K)">Keep as is</button>
      <button data-do="skip" title="Decide later (S)">Skip</button>
      <span class="sp"></span>
      <button data-reveal="${esc(it.path)}" title="Show in Finder / Explorer (F)">Show in folder</button>
      ${fileish ? `<button data-do="open" title="Open in a new tab (O)">Open</button>` : ""}
    </div>`) + '<div class="msg" id="msg"></div>';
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
  return `<div class="sec">${it.pdfs.length} PDFs are linked to this entry. Keep one, the others go to .trash</div>
    <div class="pdfgrid">${it.pdfs.map((f, i) => `<div class="pdfcol">
      <div class="pdfhead"><b>${i + 1}.</b> <span title="${esc(f.file)}">${esc(f.file)}</span></div>
      <div class="muted">${f.exists ? `${fmtSize(f.size)} · modified ${fmtDate(f.mtime)}${i === 0 ? " · listed first" : ""}` : '<span class="bad">missing on disk</span>'}</div>
      <div class="preview">${f.exists ? `<iframe src="${esc(fileUrl(f.path))}#toolbar=0&view=FitH" title="PDF ${i + 1}"></iframe>` : '<div class="none">File not found</div>'}</div>
      <button class="primary" data-keeppdf="${esc(f.file)}"${writable && f.exists ? "" : " disabled"}>Keep this one</button>
      <button data-reveal="${esc(f.path)}">Show in folder</button></div>`).join("")}</div>`;
}

function suggRow(it, x, top) {
  const replace = it.kind === "pdf" && x.has_pdf;
  const sib = top ? siblings(x.key).length : 0;
  return `<div class="sugg${top ? " top" : ""}">
    <div class="st"><div><span class="sk">${esc(x.key)}</span> <span class="muted">· ${esc(x.category)}${x.year ? " · " + esc(x.year) : ""}</span></div>
      <div class="ti" title="${esc(x.title)}">${esc(x.title)}</div>
      ${x.why ? `<div class="why">${esc(x.why)}</div>` : ""}
      ${replace ? `<div class="warn">Already has a PDF (${esc(x.pdf)}). Linking replaces it; the current one goes to .trash.</div>` : ""}</div>
    ${sib > 1 ? `<button data-linkall="${esc(x.key)}" title="Link every unhandled file whose name starts with ${esc(x.key)}"${writable ? "" : " disabled"}>Link all ${sib}</button>` : ""}
    <button class="${top ? "primary" : ""}" data-link="${esc(x.key)}" data-replace="${replace ? 1 : ""}"${writable ? "" : " disabled"}>${replace ? "Replace PDF" : "Link"}</button></div>`;
}

// unhandled files named "<key> …" (the strongest suggestion), PDF first so images follow its name
function siblings(key) {
  return T("files").list().filter((it) => !state[it.path] && it.suggestions?.[0]?.key === key && it.suggestions[0].score >= 3)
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
  if (n) { moveOn(); msg(`Linked ${n} file(s) to ${key}.`); }
}

async function search() {
  const it = curItem(), q = $("#q")?.value.trim();
  if (!it || !$("#qres")) return;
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

const curItem = () => T(curType).step ? T(curType).list().find((it) => it.path === cur[curType]) : null;

function go(delta) {
  const list = T(curType).list();
  if (!list.length) return;
  const i = list.findIndex((it) => it.path === cur[curType]);
  noPdfCat = null;
  cur[curType] = list[(i + delta + list.length) % list.length].path;
  renderMain(true);
}
// after a decision: the next item not yet handled (wrapping around), or stay
function moveOn() {
  const list = T(curType).list(), i = list.findIndex((it) => it.path === cur[curType]);
  for (let k = 1; k <= list.length; k++) {
    const it = list[(i + k) % list.length];
    if (!state[it.path]) { cur[curType] = it.path; break; }
  }
  noPdfCat = null;
  renderTypes(); renderMain(true);
}
function decide(s, text) {
  const it = curItem();
  state[it.path] = s; note[it.path] = text;
  moveOn();
}

async function stepAct(what, key, replace) {
  const it = curItem();
  if (!it) return;
  try {
    if (what === "link") {
      if (replace && !confirm(`Replace the PDF of ${key} with “${it.name}”?\nThe current PDF goes to Library/.trash.`)) return;
      const v = await apiPost("cleanup/link", { path: it.path, key, replace_pdf: !!replace });
      refreshPdf(v);
      decide("linked", `Linked to ${v.key} (${v.category}).`);
    } else if (what === "keeppdf") {
      if (!confirm(`Keep “${key}” as the only PDF of ${it.key}?\nThe other ${it.pdfs.length - 1} go to Library/.trash.`)) return;
      await apiPost("cleanup/keep-pdf", { key: it.key, file: key });
      decide("fixed", `${it.key} now has one PDF: ${key}.`);
    } else if (what === "trash") {
      if (it.kind === "folder" && !confirm(`Move the folder “${it.name}” (${it.count} files) to Library/.trash?`)) return;
      const r = await apiPost("cleanup/trash", { path: it.path });
      decide("trashed", `Moved to ${r.trash}.`);
    } else if (what === "keep") {
      await apiPost("cleanup/keep", { path: it.path, keep: true });
      decide("kept", "Kept as is. It won't be listed again (see “Kept items” to undo).");
    } else if (what === "skip") {
      decide("skipped", "Skipped.");
    } else if (what === "open") {
      chrome.tabs.create({ url: fileUrl(it.path) });
    } else if (what === "newentry") {
      const { id } = await apiPost("cleanup/to-tmp", { path: it.path });
      const title = it.name.replace(/\.pdf$/i, "").replace(/^\S+-\d{4}-\S+\s*/, "");
      const q = new URLSearchParams({ tmp: id, cleanup: it.path, title, ...(it.category ? { category: it.category } : {}) });
      await chrome.tabs.create({ url: base + "/new?" + q.toString() });
      decide("waiting", "Opened in a new tab. Once you save it there (or link it to an entry), this file goes to .trash.");
    } else if (what === "prev") go(-1);
    else if (what === "next") go(1);
  } catch (e) { msg(e.message, true); }
}

// ------------------------------------------------------------------ kept items (files and names not asked again)
async function loadKept() {
  const list = await api("cleanup/kept").catch(() => []);
  $("#keptlist").innerHTML = list.length
    ? list.map((p) => `<div class="krow"><span title="${esc(p)}">${esc(p)}</span><button data-unkeep="${esc(p)}"${writable ? "" : " disabled"}>Ask again</button></div>`).join("")
    : "None.";
}
$("#kept").addEventListener("toggle", (e) => e.target.open && loadKept());

// ------------------------------------------------------------------ events
document.addEventListener("click", async (e) => {
  const t = e.target.closest("[data-type]");
  if (t) { curType = t.dataset.type; noPdfCat = null; renderTypes(); renderMain(); $("#main").scrollTop = 0; return; }
  const cd = e.target.closest("#checkdois");
  if (cd) return checkDois(cd);
  const g = e.target.closest("[data-goto]");
  if (g) { e.preventDefault(); chrome.tabs.create({ url: base + "/search?q=" + encodeURIComponent(g.dataset.goto) }); return; }
  const u = e.target.closest("[data-unkeep]");
  if (u) {
    try { await apiPost("cleanup/keep", { path: u.dataset.unkeep, keep: false }); await load(true); loadKept(); }
    catch (err) { alert(err.message); }
    return;
  }
  const rv = e.target.closest("[data-reveal]");
  if (rv) return apiPost("cleanup/reveal", { path: rv.dataset.reveal }).catch((err) => msg(err.message, true));
  // step kinds
  const row = e.target.closest(".srow");
  if (row) { cur[curType] = row.dataset.path; noPdfCat = null; renderMain(true); return; }
  const d = e.target.closest("[data-do]");
  if (d) return stepAct(d.dataset.do);
  const kp = e.target.closest("[data-keeppdf]");
  if (kp) return stepAct("keeppdf", kp.dataset.keeppdf);
  const all = e.target.closest("[data-linkall]");
  if (all) return linkAll(all.dataset.linkall);
  const l = e.target.closest("[data-link]");
  if (l) return stepAct("link", l.dataset.link, !!l.dataset.replace);
  // list kinds
  const b = e.target.closest("button[data-act]");
  if (b) { const i = +b.closest(".item").dataset.i; run(b, () => act(i, b.dataset.act, b)); }
});

// a Rules switch: save it, check again
document.addEventListener("change", async (e) => {
  const c = e.target.closest("[data-rule]");
  if (!c) return;
  $("#summary").textContent = "Checking…";
  try { await apiPost("settings", { [c.dataset.rule]: c.checked }); await load(true); }
  catch (err) { c.checked = !c.checked; alert("Could not save: " + err.message); }
});
document.addEventListener("input", (e) => {
  const el = e.target.closest(".item");
  if (el && e.target.dataset.k === "doi") {  // the doi.org link follows what is typed
    const a = $("[data-doilink]", el); if (a) a.href = "https://doi.org/" + e.target.value.trim();
    return;
  }
  if (el && e.target.dataset.k) { clearTimeout(typing); typing = setTimeout(() => suggest(el), 200); }
});

// keys for the step kinds
document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.matches("input, textarea, select")) return;
  const it = curItem();
  if (!it) return;
  const k = e.key.toLowerCase();
  if (k === "arrowleft") { e.preventDefault(); return go(-1); }
  if (k === "arrowright") { e.preventDefault(); return go(1); }
  if (isDone(it.path) || state[it.path] === "waiting") return;
  if (k === "s") return decide("skipped", "Skipped.");
  if (it.kind === "multipdf") {
    const f = it.pdfs[+k - 1];
    if (/^[1-9]$/.test(k) && f?.exists && writable) stepAct("keeppdf", f.file);
    return;
  }
  const sugg = it.suggestions || [];
  if (/^[1-4]$/.test(k) && sugg[+k - 1] && writable) return stepAct("link", sugg[+k - 1].key, it.kind === "pdf" && sugg[+k - 1].has_pdf);
  if (!writable && "ntk".includes(k)) return;
  if (k === "n" && it.kind === "pdf") stepAct("newentry");
  else if (k === "t") stepAct("trash");
  else if (k === "k") stepAct("keep");
  else if (k === "f") $("#main .step [data-reveal]")?.click();
  else if (k === "o") stepAct("open");
  else if (k === "/") { e.preventDefault(); $("#q")?.focus(); }
});

// coming back from a new-entry tab (or Finder): check again, staying on the same kind and item
document.addEventListener("visibilitychange", () => { if (!document.hidden && items) load(true); });
$("#rescan").onclick = () => load(true);

(async () => {
  base = await serverUrl();
  const want = location.hash.slice(1);
  if (T(want)) curType = want;
  load(!!curType);
})();

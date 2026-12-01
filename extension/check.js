// Library check: every kind of problem, each with its fix. Pick a kind on the left; its items are listed
// on the right, each with the actions that fix it (and a bulk action where one is safe).
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

let base = "", report = null, writable = true, curType = null;
const done = {};  // type -> Set of item indexes fixed in this session

const ODD = /[✅ ​﻿ ]/g;
const ODD_NAME = { "✅": "✅", " ": "narrow no-break space", "​": "zero-width space", "﻿": "BOM", " ": "no-break space" };

// ------------------------------------------------------------------ the kinds of problems and their fixes
const TYPES = [
  { id: "missing_files", label: "Linked files missing on disk",
    desc: "The bib links a file that is not in the folder.",
    fix: "<b>Restore</b> it from <code>.trash</code> when a copy is there, <b>choose the file</b> again, or <b>unlink</b> it from the entry.",
    item: missingItem },
  { id: "multiple_pdfs", label: "Entries with more than one PDF",
    desc: "An entry has exactly one PDF.",
    fix: "<b>Keep one</b>: the others go to <code>.trash</code>. To compare them side by side, use Clean up.",
    item: multiItem, bulk: () => [["Compare in Clean up…", openCleanup]] },
  { id: "duplicate_keys", label: "Duplicate keys",
    desc: "The same key in two categories.",
    fix: "<b>Give the second one a new key</b> (the next free <code>-2</code>, <code>-3</code> … is suggested). Its files are renamed with it.",
    item: dupItem },
  { id: "bad_keys", label: "Keys not Author-Year-Theme",
    desc: "Keys like “smith2020learning”.",
    fix: "<b>Rename the key</b> to <code>Author-Year-Theme</code>: author and year are read from the entry, pick a theme. Its files are renamed with it.",
    item: keyItem },
  { id: "bad_names", label: "File names not strict",
    desc: "Not “<key> <Title>.pdf” / “<key> <Title> N.jpg”.",
    fix: "<b>Rename</b> the files (images become JPEG). Fix a wrong title first in the gallery's Edit. Or go through them one by one in Clean up.",
    item: namesItem, bulk: (open) => [[`Rename all ${open.length}`, () => fixAll("bad_names", (x) => apiPost("entry/fix-names", { key: x.key }))], ["One by one in Clean up…", openCleanup]] },
  { id: "unlinked_files", label: "Files not linked in a bib",
    desc: "Files in a category folder that no entry links.",
    fix: "Files named <code>&lt;key&gt; …</code> can be <b>linked in one go</b>; the rest go through <b>Clean up</b> (link, new entry, trash or keep).",
    item: unlinkedItem,
    bulk: (open) => [[`Link the ${open.filter((x) => x.key).length} named after a key`, linkNamed, !open.some((x) => x.key)], ["Clean up…", openCleanup]] },
  { id: "odd_chars", label: "Odd invisible characters",
    desc: "No-break / zero-width spaces, BOM, ✅ in a field.",
    fix: "<b>Clean</b> the field: no-break spaces become plain spaces, the rest is removed.",
    item: oddItem, bulk: (open) => [[`Clean all ${open.length}`, () => fixAll("odd_chars", (x) => apiPost("health/odd-chars", { key: x.key, field: x.field }))]] },
  { id: "no_pdf", label: "Entries without a PDF",
    desc: "Not @misc and not marked “no PDF needed”.",
    fix: "<b>Choose the PDF</b> (or drop it on the entry), <b>open its DOI</b> to download it first, or mark <b>no PDF needed</b> (it then counts as complete).",
    item: noPdfItem },
];

// ------------------------------------------------------------------ page
async function load(keepType = true) {
  try { report = await api("health"); }
  catch (e) { $("#summary").innerHTML = `<span class="bad">Service not reachable: ${esc(e.message)}</span>`; return; }
  try { writable = (await api("status")).writable; } catch {}
  $("#banner").textContent = writable ? "" : "Read-only: the other machine holds the writer lock, so nothing can be fixed here. Take over in Tools if that machine is off.";
  for (const k of Object.keys(done)) delete done[k];
  if (!keepType || !curType) curType = (TYPES.find((t) => (report[t.id] || []).length) || TYPES[0]).id;
  renderTypes(); renderMain();
}

const open = (id) => (report[id] || []).filter((_, i) => !done[id]?.has(i));

function renderTypes() {
  const total = TYPES.reduce((n, t) => n + open(t.id).length, 0);
  $("#summary").innerHTML = total ? `<b>${total}</b> problem${total === 1 ? "" : "s"} in ${TYPES.filter((t) => open(t.id).length).length} kinds` : '<span class="good">No problems found</span>';
  $("#types").innerHTML = TYPES.map((t) => {
    const n = open(t.id).length;
    return `<button class="type${t.id === curType ? " cur" : ""}" data-type="${t.id}">
      <div class="top"><span>${esc(t.label)}</span><span class="n${n ? "" : " zero"}">${n || "✓"}</span></div>
      <div class="d">${esc(t.desc)}</div></button>`;
  }).join("");
}

function renderMain() {
  const t = TYPES.find((x) => x.id === curType);
  const list = report[t.id] || [];
  const left = open(t.id);
  const bulk = t.bulk && left.length ? t.bulk(left) : [];
  $("#main").innerHTML = `<h2>${esc(t.label)} <span class="muted">(${left.length} open${list.length !== left.length ? `, ${list.length - left.length} fixed` : ""})</span></h2>
    <div class="fix">Fix: ${t.fix}
      ${bulk.length ? `<div class="bulk">${bulk.map(([label], i) => `<button data-bulk="${i}"${!writable || bulk[i][2] ? " disabled" : ""}>${esc(label)}</button>`).join("")}</div>` : ""}</div>
    ${list.length ? list.map((x, i) => `<div class="item${done[t.id]?.has(i) ? " done" : ""}" data-i="${i}">${t.item(x, i)}<div class="res"></div></div>`).join("")
      : '<div class="empty">✓ Nothing to fix here</div>'}`;
  $("#main").querySelectorAll("[data-bulk]").forEach((b) => (b.onclick = () => run(b, bulk[+b.dataset.bulk][1])));
  if (!writable) $("#main").querySelectorAll(".item button:not(.ro)").forEach((b) => (b.disabled = true));
  if (t.id === "bad_keys" || t.id === "duplicate_keys") $("#main").querySelectorAll(".item").forEach((el) => suggest(el));
}

// a fix ran for item i of the current type: grey it out with its result
function fixed(i, text) {
  (done[curType] ||= new Set()).add(i);
  const el = $(`#main .item[data-i="${i}"]`);
  if (el) {
    el.classList.add("done");
    el.querySelectorAll("button, input").forEach((b) => (b.disabled = true));
    $(".res", el).innerHTML = `<span class="good">✓ ${esc(text)}</span>`;
  }
  renderTypes();
  const h = $("#main h2 .muted");
  const t = report[curType].length, l = open(curType).length;
  if (h) h.textContent = `(${l} open, ${t - l} fixed)`;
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
async function fixAll(type, call) {
  const list = report[type];
  for (let i = 0; i < list.length; i++) {
    if (done[type]?.has(i)) continue;
    try { await call(list[i]); fixed(i, "Fixed."); } catch (e) { failed(i, e); }
  }
}

// ------------------------------------------------------------------ one item per kind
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

function multiItem(x) {
  return head(x) + x.files.map((f, j) => `<div class="acts"><button data-act="keeppdf" data-j="${j}">Keep this one</button>
    <span class="f" style="margin:0">${esc(f)}${j === 0 ? ' <span class="muted">(listed first)</span>' : ""}</span></div>`).join("");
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
    + `<div class="acts"><button class="primary" data-act="rename">Rename ${x.renames.length} file${x.renames.length === 1 ? "" : "s"}</button></div>`;
}

function unlinkedItem(x) {
  return `<div class="h"><span class="k">${esc(x.file)}</span><span class="muted">${esc(x.category)}</span></div>
    <div class="t">${x.key ? `Named after <b>${esc(x.key)}</b>: “Link the … named after a key” links it.` : "No key matches its name: link it in Clean up."}</div>`;
}

function oddItem(x) {
  const shown = esc(x.value).replace(ODD, (c) => `<mark title="${ODD_NAME[c]}">${c === "✅" ? c : "␣"}</mark>`);
  return head(x) + `<div class="f">${esc(x.field)} = ${shown}</div>
    <div class="acts"><button class="primary" data-act="odd">Clean ${esc(x.field)}</button></div>`;
}

function noPdfItem(x) {
  const link = x.doi ? "https://doi.org/" + x.doi.replace(/^https?:\/\/(dx\.)?doi\.org\//i, "") : x.url;
  const scholar = "https://scholar.google.com/scholar?q=" + encodeURIComponent(x.title);
  return head(x) + `<div class="acts">
    <button class="primary" data-act="choose" data-accept=".pdf">Choose the PDF…</button>
    ${link ? `<a href="${esc(link)}" target="_blank"><button class="ro">Open ${x.doi ? "DOI" : "link"} ↗</button></a>` : ""}
    <a href="${esc(scholar)}" target="_blank"><button class="ro">Search Scholar ↗</button></a>
    <button data-act="nopdf" title="Mark complete: this entry has no PDF to attach">No PDF needed</button>
    <span class="muted">or drop a PDF here</span></div>`;
}

// ------------------------------------------------------------------ actions
async function act(i, what, btn) {
  const x = report[curType][i];
  try {
    if (what === "restore") {
      await apiPost("health/restore", { key: x.key, file: x.file, trash: x.trash });
      fixed(i, "Restored from .trash.");
    } else if (what === "unlink") {
      if (!confirm(`Unlink “${x.file}” from ${x.key}?`)) return;
      await apiPost("entry/remove-file", { key: x.key, file: x.file });
      fixed(i, "Unlinked.");
    } else if (what === "choose") {
      const f = await pickFile(btn.dataset.accept);
      if (f) await upload(i, x, f);
    } else if (what === "keeppdf") {
      const keep = x.files[+btn.dataset.j];
      if (!confirm(`Keep “${keep}” as the only PDF of ${x.key}?\nThe other ${x.files.length - 1} go to Library/.trash.`)) return;
      await apiPost("cleanup/keep-pdf", { key: x.key, file: keep });
      fixed(i, `Kept ${keep}.`);
    } else if (what === "rekey") {
      const nk = $(".nk", btn.closest(".item")).textContent;
      const v = await apiPost("health/rekey", { category: btn.dataset.cat, key: x.key, new_key: nk });
      fixed(i, `Now ${v.key}.`);
    } else if (what === "rename") {
      await apiPost("entry/fix-names", { key: x.key });
      fixed(i, `Renamed ${x.renames.length} file(s).`);
    } else if (what === "odd") {
      await apiPost("health/odd-chars", { key: x.key, field: x.field });
      fixed(i, "Cleaned.");
    } else if (what === "nopdf") {
      await apiPost("entry/complete", { key: x.key, complete: true });
      fixed(i, "Marked: no PDF needed.");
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

async function linkNamed() {
  const r = await apiPost("health/link", {});
  report.unlinked_files.forEach((x, i) => x.key && fixed(i, `Linked to ${x.key}.`));
  alert(`Linked ${r.linked} file(s).`);
}
function openCleanup() { chrome.tabs.create({ url: chrome.runtime.getURL("cleanup.html") }); }

// ------------------------------------------------------------------ events
document.addEventListener("click", (e) => {
  const t = e.target.closest("[data-type]");
  if (t) { curType = t.dataset.type; renderTypes(); renderMain(); $("#main").scrollTop = 0; return; }
  const g = e.target.closest("[data-goto]");
  if (g) { e.preventDefault(); chrome.tabs.create({ url: base + "/search?q=" + encodeURIComponent(g.dataset.goto) }); return; }
  const b = e.target.closest("button[data-act]");
  if (b) { const i = +b.closest(".item").dataset.i; run(b, () => act(i, b.dataset.act, b)); }
});
let typing;
document.addEventListener("input", (e) => {
  const el = e.target.closest(".item");
  if (el && e.target.dataset.k) { clearTimeout(typing); typing = setTimeout(() => suggest(el), 200); }
});
// drop a PDF on an entry without one
document.addEventListener("dragover", (e) => {
  const el = e.target.closest(".item");
  if (curType !== "no_pdf" || !el || el.classList.contains("done")) return;
  e.preventDefault(); el.classList.add("drop");
});
document.addEventListener("dragleave", (e) => e.target.closest?.(".item")?.classList.remove("drop"));
document.addEventListener("drop", async (e) => {
  const el = e.target.closest(".item");
  if (curType !== "no_pdf" || !el) return;
  e.preventDefault(); el.classList.remove("drop");
  const f = e.dataTransfer.files[0], i = +el.dataset.i;
  if (f && writable) upload(i, report[curType][i], f).catch((err) => failed(i, err));
});
document.addEventListener("visibilitychange", () => { if (!document.hidden && report) load(true); });
$("#rescan").onclick = () => load(true);

(async () => { base = await serverUrl(); load(false); })();

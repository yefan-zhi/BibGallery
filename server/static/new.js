// New-entry page. Query params: tmp=<uploaded pdf id>, url=<source url>, title=<tab title>, category=<preselect>,
// cleanup=<Library-relative path of a stray PDF (folder clean-up); it goes to .trash once saved or linked>
import * as pdfjsLib from "/static/pdfjs/build/pdf.mjs";
pdfjsLib.GlobalWorkerOptions.workerSrc = "/static/pdfjs/build/pdf.worker.mjs";

const $ = (s) => document.querySelector(s);
const params = new URLSearchParams(location.search);
let pdfTmp = params.get("tmp");
let pdfBytes = null;  // a copy of the PDF, to upload again if the server dropped the upload (older than a day)
const srcUrl = params.get("url") || "";
let fields = {};
let entryType = "article";  // always the type written in the BibTeX
let derived = { author: "", year: "" };  // what the BibTeX last gave, so hand edits of author/year survive
let dupList = [];

async function api(path, opts = {}) {
  const r = await fetch("/api/" + path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
const post = (p, b) => api(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// POST with the uploaded PDF; if the server no longer has the upload, upload the kept copy again and retry once
async function postWithPdf(path, body) {
  try { return await post(path, { ...body, pdf_tmp: pdfTmp }); }
  catch (e) {
    if (!pdfTmp || !pdfBytes || !/upload expired|bad upload id/.test(e.message)) throw e;
    pdfTmp = (await api("tmp", { method: "POST", body: pdfBytes.slice(0) })).id;
    return await post(path, { ...body, pdf_tmp: pdfTmp });
  }
}

// After a save/link, this tab becomes the stored PDF in the BibGallery reader.
function openStored(r) {
  const stray = params.get("cleanup");
  if (stray) {  // the library now holds a copy: retire the stray original (keepalive survives the navigation)
    fetch("/api/cleanup/trash", { method: "POST", keepalive: true, headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: stray }) }).catch(() => {});
  }
  if (!r.pdf) return false;
  location.replace("/view/" + encodeURIComponent(r.category) + "/" + encodeURIComponent(r.pdf));
  return true;
}

// ------------------------------------------------------------ identifiers
const DOI_RE = /\b(10\.\d{4,9}\/[^\s"<>{}]+)/i;
const ARXIV_RE = /arxiv[:\s/]*(?:abs\/|pdf\/)?(\d{4}\.\d{4,5})(v\d+)?/i;
function cleanDoi(d) { return d.replace(/[.,;)\]]+$/, "").replace(/\.pdf$/i, ""); }
function idsFromText(t) {
  const out = {};
  const d = t.match(DOI_RE); if (d) out.doi = cleanDoi(d[1]);
  const a = t.match(ARXIV_RE); if (a) out.arxiv = a[1];
  return out;
}

async function readPdf(data) {
  const doc = await pdfjsLib.getDocument({ data }).promise;
  // preview page 1
  const page = await doc.getPage(1);
  const vp = page.getViewport({ scale: 0.6 });
  const c = document.createElement("canvas"); c.width = vp.width; c.height = vp.height;
  await page.render({ canvasContext: c.getContext("2d"), viewport: vp }).promise;
  $("#preview").replaceChildren(c);
  // metadata + text
  const meta = await doc.getMetadata().catch(() => ({}));
  let text = "", bigLines = [];
  for (let i = 1; i <= Math.min(2, doc.numPages); i++) {
    const p = await doc.getPage(i);
    const tc = await p.getTextContent();
    text += tc.items.map((it) => it.str).join(" ") + "\n";
    if (i === 1) {
      const items = tc.items.filter((it) => it.str.trim()).map((it) => ({ s: it.str, h: Math.abs(it.transform[3]) }));
      const maxH = Math.max(...items.map((x) => x.h));
      bigLines = items.filter((x) => x.h >= maxH * 0.9).map((x) => x.s);
    }
  }
  const info = meta.info || {};
  const xmp = meta.metadata ? JSON.stringify(meta.metadata.getAll?.() || {}) : "";
  const ids = { ...idsFromText(text), ...idsFromText(xmp), ...idsFromText(info.Subject || ""), ...idsFromText(srcUrl) };
  let title = (info.Title || "").trim();
  if (!title || title.length < 10 || /^(untitled|microsoft|document|\S+\.(docx?|pdf|tex))/i.test(title)) title = bigLines.join(" ").replace(/\s+/g, " ").trim();
  return { ids, title };
}

// ------------------------------------------------------------ bibtex builder
function toBib() {
  const key = $("#key").textContent;
  const lines = Object.entries(fields).filter(([, v]) => v !== "" && v != null).map(([k, v]) => `\t${k} = {${v}}`);
  return `@${entryType}{${key},\n${lines.join(",\n")}\n}\n`;
}
// put `key` into the BibTeX box's "@type{key," without rewriting the rest (keeps the caret while typing)
function setBibKey(key) {
  const ta = $("#bib"), t = ta.value;
  if (!t.trim()) { ta.value = toBib(); return; }
  const m = t.match(/@(\w+)\s*\{\s*([^,\s]*)\s*,/);
  if (!m) return;
  const head = `@${m[1]}{${key},`;
  if (m[0] === head) return;
  const end = m.index + m[0].length, delta = head.length - m[0].length;
  const [a, b] = [ta.selectionStart, ta.selectionEnd], focused = document.activeElement === ta;
  ta.value = t.slice(0, m.index) + head + t.slice(end);
  if (focused) ta.setSelectionRange(a >= end ? a + delta : a, b >= end ? b + delta : b);
}
function showType() {}  // the type is whatever the BibTeX says; not shown separately

// ------------------------------------------------------------ key from the PDF's file name
// A PDF named the BibGallery way ("Author-2020-Theme[-n] Title.pdf") keeps that key: author, year,
// theme (and category) come from it, and a DOI lookup only fills the BibTeX.
let fileKey = null;
async function detectFileKey(names) {
  for (const n of names.filter(Boolean)) {
    const r = await api("key-from-name?name=" + encodeURIComponent(n)).catch(() => ({}));
    if (!r.token) continue;
    fileKey = r;
    derived = { author: "", year: "" };
    $("#author").value = r.author; $("#year").value = r.year; $("#theme").value = r.theme;
    if (r.category && !params.get("category") && r.category !== $("#cat").value) { $("#cat").value = r.category; await loadThemes(); }
    $("#keynote").innerHTML = r.taken
      ? `<div class="msg warn">The file name starts with <b>${esc(r.taken.key)}</b>, which is already in ${esc(r.taken.category)}: “${esc(r.taken.title)}”.${pdfTmp ? ` <button class="linkbtn" data-key="${esc(r.taken.key)}">${r.taken.pdf ? "Replace its PDF with this one" : "Link this PDF to it"}</button>` : ""}\nIf it is a different paper, save it as a new entry (key ${esc(r.key)}).</div>`
      : `<div class="muted">Key taken from the file name: ${esc(r.token)}</div>`;
    updateKey();
    return r;
  }
  return null;
}
function fromBibText(t) {
  // light parser for the editable box: @type{key, field = {value}, ...}
  const head = t.match(/@(\w+)\s*\{\s*([^,\s]*)\s*,/);
  const out = {};
  const re = /(\w+)\s*=\s*(\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}|"([^"]*)"|(\d+))/g;
  let m;
  while ((m = re.exec(t))) out[m[1].toLowerCase()] = m[3] ?? m[4] ?? m[5];
  return { type: head?.[1]?.toLowerCase(), key: head?.[2], fields: out };
}

let keyTimer;
function updateKey() {
  clearTimeout(keyTimer);
  keyTimer = setTimeout(async () => {
    const a = $("#author").value, y = $("#year").value, t = $("#theme").value;
    // key not settled yet: leave whatever key the BibTeX box has (Save stays blocked until it is)
    if (!a || !y || !t) { $("#key").textContent = "—"; return; }
    const fk = fileKey && a === fileKey.author && y === fileKey.year && t === fileKey.theme ? fileKey.key : null;
    const r = fk ? { key: fk } : await api(`suggest-key?author=${encodeURIComponent(a)}&year=${encodeURIComponent(y)}&theme=${encodeURIComponent(t)}`);
    $("#key").textContent = r.key;
    setBibKey(r.key);
  }, 200);
}

function showDups(d) {
  dupList = d || [];
  $("#dups").innerHTML = dupList.length
    ? `<div class="msg warn">⚠ This looks like an entry already in the library:\n${dupList.map((x) => `• <a href="/c/${encodeURIComponent(x.category)}#${encodeURIComponent(x.theme)}" target="_blank">${esc(x.key)}</a> (${esc(x.category)}) — ${esc(x.title)}${pdfTmp ? ` <button class="linkbtn" data-key="${esc(x.key)}">${x.pdf ? "Replace its PDF with this one" : "Link this PDF to it"}</button>` : ""}`).join("\n")}\nIf it is a different paper, tick “Save even if duplicate”; the key gets a -2/-3 suffix automatically.</div>`
    : "";
}

function applyResult(r) {
  fields = { ...r.fields };
  suggestLinks(r.fields);
  entryType = r.entry_type || "article";
  showType();
  derived = { author: r.author_part || "", year: r.year || "" };
  if (!fileKey) {  // a key from the file name wins over the metadata
    $("#author").value = derived.author;
    $("#year").value = derived.year;
  }
  showDups(r.duplicates);
  $("#cands").innerHTML = "";
  $("#bib").value = toBib();
  updateKey();
}

async function doLookup() {
  const raw = $("#ident").value.trim();
  const ids = idsFromText(raw);
  if (!ids.doi && !ids.arxiv && /^\d{4}\.\d{4,5}/.test(raw)) ids.arxiv = raw;
  $("#lookmsg").textContent = "Looking up…";
  try {
    // no DOI in the PDF: a ScienceDirect URL still names the article (pii=S…), which gives the DOI
    const pii = !ids.doi && !ids.arxiv ? (srcUrl.match(/[?&]pii=(S[0-9X]{16})|\/pii\/(S[0-9X]{16})/i) || []).slice(1).find(Boolean) : "";
    const r = await post("lookup", { ...ids, pii: pii || "", title: $("#titleguess").value });
    if (r.result) {
      if (!raw && r.result.fields?.doi) $("#ident").value = r.result.fields.doi;
      $("#lookmsg").innerHTML = `<span class="ok">✓ Found via ${esc(r.result.source)}</span>`;
      applyResult(r.result);
    } else if (r.candidates.length) {
      candTitles = r.candidates.slice(0, 5).map((c) => ({ title: c.fields.title, doi: c.fields.doi }));
      suggestLinks(fields);
      $("#lookmsg").textContent = "No identifier found; pick the matching record (or paste BibTeX):";
      $("#cands").innerHTML = r.candidates.map((c, i) => `<div class="cand" data-i="${i}"><b>${esc(c.fields.title)}</b><br><span class="muted">${esc(c.fields.author || "")} · ${esc(c.fields.year || "")} · ${esc(c.fields.journal || c.fields.booktitle || "")} · ${esc(c.fields.doi || "")}</span></div>`).join("");
      $("#cands").onclick = (e) => { const el = e.target.closest(".cand"); if (el) { applyResult(r.candidates[+el.dataset.i]); $("#lookmsg").innerHTML = '<span class="ok">✓ Using selected record</span>'; } };
    } else {
      $("#lookmsg").innerHTML = `<span class="warn">Lookup failed: ${esc(r.errors.join("; "))}\nPaste BibTeX below, or fill the BibTeX box by hand.</span>`;
      $("#pastebox").open = true;
    }
  } catch (e) {
    $("#lookmsg").innerHTML = `<span class="warn">${esc(e.message)}</span>`;
    $("#pastebox").open = true;
  }
}

async function loadCategories() {
  const cats = await api("categories");
  const want = params.get("category");
  $("#cat").innerHTML = cats.map((c) => `<option${c.name === want ? " selected" : ""}>${c.name}</option>`).join("") + `<option value="__new">＋ New category…</option>`;
  await loadThemes();
}
async function loadThemes() {
  if ($("#cat").value === "__new") {
    const name = prompt("New category name (e.g. Shell-Structures):");
    if (!name) { $("#cat").selectedIndex = 0; return loadThemes(); }
    const r = await post("category/create", { name });
    await loadCategoriesKeep(r.name);
    return;
  }
  const ts = await api("themes?category=" + encodeURIComponent($("#cat").value));
  $("#themes").innerHTML = ts.map((t) => `<option value="${esc(t.theme)}">${t.count} entries</option>`).join("");
}
async function loadCategoriesKeep(name) {
  const cats = await api("categories");
  $("#cat").innerHTML = cats.map((c) => `<option${c.name === name ? " selected" : ""}>${c.name}</option>`).join("") + `<option value="__new">＋ New category…</option>`;
  await loadThemes();
}

// ------------------------------------------------------------ wiring
$("#lookup").onclick = doLookup;
$("#cat").onchange = loadThemes;
["#author", "#year", "#theme"].forEach((s) => $(s).addEventListener("input", updateKey));
// Editing the BibTeX box: type, author and year follow it (author/year only when the BibTeX's own
// value changed, so a hand-edited key part is not overwritten by unrelated edits).
let bibTimer, bibSeq = 0;
$("#bib").addEventListener("input", () => {
  clearTimeout(bibTimer);
  bibTimer = setTimeout(async () => {
    const text = $("#bib").value, my = ++bibSeq;
    const p = fromBibText(text);
    if (p.fields && Object.keys(p.fields).length) fields = p.fields;
    if (p.type) { entryType = p.type; showType(); }
    let r;
    try { r = await post("parse-bibtex", { bibtex: text.replace(/@(\w+)\s*\{\s*—?\s*,/, "@$1{tmp,") }); } catch { return; }
    if (my !== bibSeq) return;
    if (r.author_part && r.author_part !== derived.author && !fileKey) $("#author").value = r.author_part;
    if (r.year && r.year !== derived.year && !fileKey) $("#year").value = r.year;
    derived = { author: r.author_part || "", year: r.year || "" };
    showDups(r.duplicates);
    updateKey();  // once author, year and theme are known, the box always carries that key (e.g. after a paste)
  }, 400);
});
// Paste box: read as soon as something is pasted or typed
let pasteTimer;
$("#paste").addEventListener("input", () => {
  clearTimeout(pasteTimer);
  pasteTimer = setTimeout(async () => {
    const t = $("#paste").value.trim();
    if (!t) return ($("#pastemsg").textContent = "");
    try {
      applyResult(await post("parse-bibtex", { bibtex: t }));
      $("#pastemsg").innerHTML = '<span class="ok">✓ Using pasted BibTeX</span>';
      $("#lookmsg").textContent = "";
    } catch (e) { $("#pastemsg").innerHTML = `<span class="warn">${esc(e.message)}</span>`; }
  }, 400);
});
$("#pdffile").onchange = async () => {
  const f = $("#pdffile").files[0]; if (!f) return;
  const buf = await f.arrayBuffer();
  pdfBytes = buf.slice(0);
  pdfTmp = (await api("tmp", { method: "POST", body: buf })).id;
  await detectFileKey([f.name]);
  await analyse(new Uint8Array(buf));
};
$("#save").onclick = async () => {
  $("#savemsg").textContent = "";
  const key = $("#key").textContent;
  if (!key || key === "—") return ($("#savemsg").innerHTML = '<span class="warn">Fill author, year and theme first.</span>');
  const p = fromBibText($("#bib").value);
  try {
    const body = { category: $("#cat").value, bibtex: $("#bib").value, key: p.key || key, force: $("#force").checked };
    const r = pdfTmp ? await postWithPdf("entry/create", body) : await post("entry/create", { ...body, pdf_tmp: null });
    if (openStored(r)) return;
    const view = r.pdf ? `<a href="/view/${encodeURIComponent(r.category)}/${encodeURIComponent(r.pdf)}">open in reader (screenshots)</a> · ` : "";
    $("#savemsg").innerHTML = `<div class="ok">✓ Saved <b>${esc(r.key)}</b> to ${esc(r.category)}.\n${view}<a href="/c/${encodeURIComponent(r.category)}#${encodeURIComponent(r.theme)}">open gallery</a></div>`;
    $("#save").disabled = true;
  } catch (e) {
    $("#savemsg").innerHTML = `<span class="warn">${esc(e.message)}</span>`;
  }
};

async function analyse(data) {
  try {
    const { ids, title } = await readPdf(data);
    $("#ident").value = ids.doi || ids.arxiv || "";
    $("#titleguess").value = title || params.get("title") || "";
    suggestLinks(ids.doi ? { doi: ids.doi } : {});
    await doLookup();
  } catch (e) {
    $("#lookmsg").innerHTML = `<span class="warn">Could not read PDF: ${esc(e.message)}</span>`;
  }
}

(async function init() {
  $("#src").textContent = params.get("cleanup") ? `From the library folder: ${params.get("cleanup")} (moved to .trash once saved)`
    : srcUrl ? "From: " + srcUrl : "";
  await loadCategories();
  $("#bib").value = toBib();
  showType();
  const base = (u) => { try { return decodeURIComponent(new URL(u).pathname.split("/").pop()); } catch { return ""; } };
  await detectFileKey([(params.get("cleanup") || "").split("/").pop(), base(srcUrl), params.get("title")]);
  const fromUrl = idsFromText(srcUrl);
  if (pdfTmp) {
    const buf = await (await fetch("/tmp/" + pdfTmp)).arrayBuffer();
    pdfBytes = buf.slice(0);
    await analyse(new Uint8Array(buf));
  } else if (fromUrl.doi || fromUrl.arxiv) {
    $("#ident").value = fromUrl.doi || fromUrl.arxiv; doLookup();
  }
})();

// ------------------------------------------------------------ link to an existing entry (no PDF yet)
let entries = [];  // every entry in the library (with .pdf when it has one)
let candTitles = [];  // titles / DOIs of the lookup's candidate records (no DOI in the PDF)
const words = (t) => new Set(String(t || "").toLowerCase().replace(/<[^>]+>|[{}\\]/g, "").match(/[a-z0-9]{3,}/g) || []);
// Dice coefficient on title words (symmetric: one shared word between a short and a long title stays low)
function sim(a, b) { const A = words(a), B = words(b); if (!A.size || !B.size) return 0; let n = 0; for (const w of A) if (B.has(w)) n++; return 2 * n / (A.size + B.size); }
const normDoi = (d) => String(d || "").toLowerCase().replace(/^https?:\/\/(dx\.)?doi\.org\//, "").trim();
function linkRow(x, sugg) {
  return `<div class="lrow${sugg ? " sugg" : ""}"><div class="lt"><b>${esc(x.key)}</b> · ${esc(x.category)}<span title="${esc(x.title)}">${esc(x.title)}</span></div>
    <button class="linkbtn" data-key="${esc(x.key)}"${x.pdf ? ` title="Has a PDF: ${esc(x.pdf)}"` : ""}>${x.pdf ? "Replace PDF" : "Link PDF"}</button></div>`;
}
// the last entries used in the gallery (clicked, images viewed, PDF opened…), newest first; see markRecent in gallery.js
async function showRecent() {
  let keys = [];
  try { keys = JSON.parse(localStorage.getItem("bg-recent") || "[]"); } catch {}
  const got = [];
  for (const k of keys) {
    if (got.length >= 3) break;
    try { got.push(await api("entry?key=" + encodeURIComponent(k))); } catch {}  // deleted or renamed: skip
  }
  $("#linkrecent").innerHTML = got.length ? `<label>Recently used</label>` + got.map((x) => linkRow(x, false)).join("") : "";
}
let promptDismissed = false;
// Is the PDF already in the library? Same DOI, or a similar title (the title read from the PDF, the looked-up
// record's, or a candidate record's), against every entry: one with a PDF already is offered for replacing.
function suggestLinks(f) {
  if (!pdfTmp || !entries.length) return;
  // a title search returns loose candidates: only those whose title matches the PDF's own count
  const own = $("#titleguess").value, cands = candTitles.filter((c) => own && sim(own, c.title) >= 0.6);
  const dois = new Set([f?.doi, ...cands.map((c) => c.doi)].map(normDoi).filter(Boolean));
  const titles = [f?.title, own, ...cands.map((c) => c.title)].filter(Boolean);
  const scored = entries.map((x) => { const d = dois.has(normDoi(x.doi));
      return { x, doi: d, s: d ? 2 : Math.max(0, ...titles.map((t) => sim(t, x.title))) }; })
    .filter((o) => o.s >= 0.6).sort((a, b) => b.s - a.s).slice(0, 3);
  $("#linksugg").innerHTML = scored.length
    ? `<label>Suggested (same DOI or similar title)</label>` + scored.map((o) => linkRow(o.x, true)).join("") : "";
  showPrompt(scored);
}
function showPrompt(scored) {
  const el = $("#linkprompt");
  if (promptDismissed || !scored.length || !pdfTmp) { el.style.display = "none"; return; }
  const best = scored[0], x = best.x;
  const why = best.doi ? "Same DOI" : `Title match ${Math.round(Math.min(best.s, 1) * 100)}%`;
  el.innerHTML = `
    <div class="q">Is this <b>${esc(x.key)}</b>? It is already in <i>${esc(x.category)}</i>${x.pdf ? " <b>with a PDF</b>" : " but has no PDF yet"}.</div>
    <div class="t">${esc(x.title)}${x.year ? " (" + esc(x.year) + ")" : ""}</div>
    <div class="why">${why}${x.pdf ? ` · its PDF: <a href="/view/${encodeURIComponent(x.category)}/${encodeURIComponent(x.pdf)}" target="_blank">${esc(x.pdf)}</a>` : ""}</div>
    <div class="acts"><button class="primary linkbtn" data-key="${esc(x.key)}">${x.pdf ? "Replace its PDF with this one" : "Link PDF to " + esc(x.key)}</button>
      <button id="lp-no">No, it's a new paper</button></div>
    ${scored.length > 1 ? `<div class="others">Or: ${scored.slice(1).map((o) => `<a class="linkbtn" data-key="${esc(o.x.key)}">${esc(o.x.key)}</a>`).join(" · ")}</div>` : ""}`;
  el.style.display = "";
  $("#lp-no").onclick = () => { promptDismissed = true; el.style.display = "none"; };
}
function searchLinks() {
  const q = $("#linkq").value.trim().toLowerCase();
  if (!q) return ($("#linkres").innerHTML = "");
  const terms = q.split(/\s+/);
  const hits = entries.filter((x) => { const h = `${x.key} ${x.title} ${x.author} ${x.year} ${x.category}`.toLowerCase(); return terms.every((t) => h.includes(t)); }).slice(0, 12);
  $("#linkres").innerHTML = hits.map((x) => linkRow(x, false)).join("") || '<div class="muted">No entry matches.</div>';
}
async function linkTo(key, btn) {
  document.querySelectorAll(".linkerr").forEach((el) => el.remove());
  const has = !!entries.find((x) => x.key === key)?.pdf;
  if (!confirm(has ? `${key} already has a PDF.\nReplace it with this one? (the old PDF goes to .trash)` : `Link this PDF to ${key}?`)) return;
  try {
    if (!pdfTmp) throw new Error("No PDF on this page to link.");
    const r = await postWithPdf("entry/attach-tmp", { key });
    pdfTmp = null;
    if (openStored(r)) return;
    const view = `/view/${encodeURIComponent(r.category)}/${encodeURIComponent(r.pdf)}`;
    const html = `<div class="ok">✓ Linked to <b>${esc(r.key)}</b> as “${esc(r.pdf)}”.\n<a href="${view}">open in reader (screenshots)</a> · <a href="/c/${encodeURIComponent(r.category)}#${encodeURIComponent(r.theme)}">open gallery</a></div>`;
    $("#linkmsg").innerHTML = html; $("#savemsg").innerHTML = html;
    $("#linkprompt").innerHTML = html; $("#linkprompt").style.display = "";
    $("#save").disabled = true;
    document.querySelectorAll(".linkbtn").forEach((b) => (b.disabled = true));
  } catch (e) {
    // right under the button that was clicked: the card's own message line can be off screen
    const msg = `<div class="msg warn linkerr">Could not link to ${esc(key)}: ${esc(e.message)}</div>`;
    const at = btn?.closest(".lrow, .acts, .others, .msg");
    if (at) at.insertAdjacentHTML("afterend", msg); else $("#linkmsg").innerHTML = msg;
  }
}
document.addEventListener("click", (e) => { const b = e.target.closest(".linkbtn"); if (b) { e.preventDefault(); linkTo(b.dataset.key, b); } });
$("#linkq").addEventListener("input", searchLinks);
async function initLinks() {
  entries = await api("no-pdf?all=1");
  const show = () => { $("#linkcard").style.display = pdfTmp ? "" : "none"; suggestLinks(fields); };
  show();
  showRecent();
  // back from the gallery in another tab: the list follows
  window.addEventListener("storage", (e) => { if (e.key === "bg-recent") showRecent(); });
  window.addEventListener("focus", showRecent);
  $("#pdffile").addEventListener("change", () => setTimeout(show, 500));
  $("#titleguess").addEventListener("change", () => suggestLinks(fields));
}
initLinks();

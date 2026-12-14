// New-entry page. Query params: tmp=<uploaded pdf id>, url=<source url>, title=<tab title>, category=<preselect>,
// cleanup=<Library-relative path of a stray PDF (folder clean-up); it goes to .trash once saved or linked>,
// page=<uploaded JSON id>: what a web page says about itself (see pageMetaInTab in the extension)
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
// importing a .bib file one entry at a time (see import.js): {file, items: [{bibtex, title}], i, added, skipped,
// cat, theme}. Each entry is this page with its BibTeX filled in; category and theme carry over from the last save.
let importQ = null;
if (params.get("import")) { try { importQ = JSON.parse(sessionStorage.getItem("bg-import") || "null"); } catch {} }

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
  markRecent(r.key);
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

// Every page in the left card, to scroll through; a page is drawn when it comes into view (at the box's width, sharp)
async function showPreview(doc) {
  const box = $("#preview");
  $("#pickpdf").hidden = true;  // the PDF is here: no file picker
  const first = (await doc.getPage(1)).getViewport({ scale: 1 });
  const canvases = [];
  for (let i = 1; i <= doc.numPages; i++) {
    const c = document.createElement("canvas");
    c.width = first.width; c.height = first.height;  // placeholder size until drawn
    c.dataset.page = i; canvases.push(c);
  }
  box.replaceChildren(...canvases);
  box.scrollTop = 0;
  const io = new IntersectionObserver((seen) => {
    for (const e of seen) {
      if (!e.isIntersecting) continue;
      const c = e.target; io.unobserve(c);
      doc.getPage(+c.dataset.page).then((p) => {
        const w = Math.max(box.clientWidth - 12, 100) * (devicePixelRatio || 1);
        const vp = p.getViewport({ scale: w / p.getViewport({ scale: 1 }).width });
        c.width = vp.width; c.height = vp.height;
        return p.render({ canvasContext: c.getContext("2d"), viewport: vp }).promise;
      }).catch(() => {});
    }
  }, { root: box, rootMargin: "400px 0px" });
  canvases.forEach((c) => io.observe(c));
}

async function readPdf(data) {
  const doc = await pdfjsLib.getDocument({ data }).promise;
  showPreview(doc);  // not waited for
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
// set (or add / remove) one field in the BibTeX box without rewriting the rest (keeps the caret while typing)
const BIB_VAL = String.raw`\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}|"[^"]*"|\d+`;
function setBibField(name, value) {
  const ta = $("#bib"), t = ta.value;
  if (!t.trim()) { fields[name] = value; ta.value = toBib(); return; }
  const re = new RegExp(String.raw`([ \t]*\r?\n?[ \t]*)\b${name}\s*=\s*(?:${BIB_VAL})(\s*,)?`, "i");
  const m = t.match(re);
  let out;
  if (m && value) out = t.slice(0, m.index) + `${m[1]}${name} = {${value}}${m[2] || ""}` + t.slice(m.index + m[0].length);
  else if (m) {  // emptied: drop the field with its comma (the one after it, or before it if it was the last field)
    let before = t.slice(0, m.index);
    if (!m[2] && !/@\w+\s*\{[^,]*,\s*$/.test(before)) before = before.replace(/,\s*$/, "");
    out = before + t.slice(m.index + m[0].length);
  } else if (value) {
    const end = t.lastIndexOf("}");
    if (end < 0) return;
    const body = t.slice(0, end).replace(/[\s,]*$/, "");
    const sep = /@\w+\s*\{[^,]*,$/.test(body) ? "\n" : ",\n";  // no field yet: right after "@type{key,"
    out = body + `${sep}\t${name} = {${value}}\n` + t.slice(end);
  } else return;
  if (out === t) return;
  ta.value = out;
  if (value) fields[name] = value; else delete fields[name];
}
const plainBib = (v) => String(v || "").replace(/[{}]/g, "").replace(/\s+/g, " ").trim();
// the BibTeX's DOI and title into their inputs (not while the input is being typed in)
function inputsFromBib(f) {
  const set = (sel, v) => { const el = $(sel); if (document.activeElement !== el && v && el.value !== v) el.value = v; };
  set("#ident", f.doi ? String(f.doi).replace(/^https?:\/\/(dx\.)?doi\.org\//i, "") : "");
  set("#titleguess", plainBib(f.title));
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
    $("#theme").classList.remove("dflt", "auto");
    if (r.category && !params.get("category")) { $("#cat").classList.remove("dflt", "auto"); if (r.category !== $("#cat").value) { $("#cat").value = r.category; await loadThemes(); } }
    $("#keynote").innerHTML = r.taken
      ? `<div class="msg warn">The file name starts with <b>${esc(r.taken.key)}</b>, which is already in ${esc(r.taken.category)}: “${esc(r.taken.title)}”.${pdfTmp ? ` <button class="linkbtn" data-key="${esc(r.taken.key)}">${r.taken.pdf ? "Replace its PDF with this one" : "Link this PDF to it"}</button>` : ""}\nIf it is a different paper, save it as a new entry (key ${esc(r.key)}).</div>`
      : `<div class="muted">Key taken from the file name: ${esc(r.token)}</div>`;
    updateKey();
    return r;
  }
  return null;
}
// 'Author-2020-Some-Theme-2' -> 'Some-Theme' (as analyse_citation_key on the server)
function themeOfKey(k) { const m = String(k || "").match(/-(\d{4})-(.+)$/); return m ? m[2].replace(/-\d+$/, "") : ""; }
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
    ? `<div class="msg warn">⚠ This looks like an entry already in the library:\n${dupList.map((x) => `• <a href="/c/${encodeURIComponent(x.category)}#${encodeURIComponent(x.theme)}" target="_blank">${esc(x.key)}</a> (${esc(x.category)}) — ${esc(x.title)}${pdfTmp ? ` <button class="linkbtn" data-key="${esc(x.key)}">${x.pdf ? "Replace its PDF with this one" : "Link this PDF to it"}</button>` : ""}`).join("\n")}\nIf it is a different paper, just save it (you will be asked to confirm); the key gets a -2/-3 suffix automatically.</div>`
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
  inputsFromBib(fields);
  updateKey();
  guessPlace();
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
      autoFindPdf();
    } else if (r.candidates.length) {
      candTitles = r.candidates.slice(0, 5).map((c) => ({ title: c.fields.title, doi: c.fields.doi }));
      suggestLinks(fields);
      $("#lookmsg").textContent = "No identifier found; pick the matching record above (or paste BibTeX):";
      $("#cands").innerHTML = r.candidates.slice(0, 2).map((c, i) => `<div class="cand" data-i="${i}"><b>${esc(c.fields.title)}</b><br><span class="muted">${esc(c.fields.author || "")} · ${esc(c.fields.year || "")} · ${esc(c.fields.journal || c.fields.booktitle || "")} · ${esc(c.fields.doi || "")}</span></div>`).join("");
      $("#cands").onclick = (e) => { const el = e.target.closest(".cand"); if (el) { applyResult(r.candidates[+el.dataset.i]); $("#lookmsg").innerHTML = '<span class="ok">✓ Using selected record</span>'; autoFindPdf(); } };
    } else {
      $("#lookmsg").innerHTML = `<span class="warn">Lookup failed: ${esc(r.errors.join("; "))}\nPaste BibTeX into the box above, or fill it by hand.</span>`;
    }
  } catch (e) {
    $("#lookmsg").innerHTML = `<span class="warn">${esc(e.message)}</span>`;
  }
}

let catList = [], themeList = [];  // [{name, entries}], [{theme, count}]: what the two dropdowns offer
async function loadCategories(name = params.get("category")) {
  catList = await api("categories");
  $("#cat").value = catList.some((c) => c.name === name) ? name : catList[0]?.name || "";
  await loadThemes();
}
async function loadThemes() {
  themeList = await api("themes?category=" + encodeURIComponent($("#cat").value));
}
async function newCategory() {
  const name = prompt("New category name (e.g. Shell-Structures):")?.trim();
  if (!name || !confirm(`Create the new category “${name}”?`)) return false;
  const r = await post("category/create", { name });
  await loadCategories(r.name);
  return true;
}

// ------------------------------------------------------------ the category / theme dropdowns
// drawn by the shared dropdown.js (one look on every page); the theme's list is every theme of the category
// until something is typed, then the themes containing it
const dropdown = (el, items, pick, opts) => window.bgDropdown(el, items, pick, opts);
dropdown($("#cat"),
  () => [...catList.map((c) => ({ value: c.name, note: `${c.entries} ${c.entries === 1 ? "entry" : "entries"}` })), { add: true, value: "", label: "＋ New category…" }],
  async (it) => {
    if (it.add) { if (!(await newCategory())) return; }
    else if (it.value !== $("#cat").value) { $("#cat").value = it.value; await loadThemes(); }
    confirmPick(["cat"]);
    updateKey();
    guessPlace();  // the theme, within the category picked
  });
dropdown($("#theme"),
  () => themeList.map((t) => ({ value: t.theme, note: `${t.count} ${t.count === 1 ? "entry" : "entries"}` })),
  (it) => { $("#theme").value = it.value; confirmPick(["theme"]); updateKey(); },
  { typed: true, none: "No match: a new theme" });

// ------------------------------------------------------------ wiring
$("#lookup").onclick = doLookup;
["#author", "#year", "#theme"].forEach((s) => $(s).addEventListener("input", updateKey));
// Editing (or pasting into) the BibTeX box: type, DOI, title, author and year follow it (author/year only when
// the BibTeX's own value changed, so a hand-edited key part is not overwritten by unrelated edits); the key
// does not: it is always made from author, year and theme. The other way round, see the inputs below.
let bibTimer, bibSeq = 0;
function syncFromBib(delay = 400) {
  clearTimeout(bibTimer);
  bibTimer = setTimeout(async () => {
    const text = $("#bib").value, my = ++bibSeq;
    const p = fromBibText(text);
    if (p.fields && Object.keys(p.fields).length) { fields = p.fields; inputsFromBib(fields); }
    if (p.type) { entryType = p.type; showType(); }
    let r;
    try { r = await post("parse-bibtex", { bibtex: text.replace(/@(\w+)\s*\{\s*—?\s*,/, "@$1{tmp,") }); } catch { return; }
    if (my !== bibSeq) return;
    if (r.author_part && r.author_part !== derived.author && !fileKey) $("#author").value = r.author_part;
    if (r.year && r.year !== derived.year && !fileKey) $("#year").value = r.year;
    derived = { author: r.author_part || "", year: r.year || "" };
    showDups(r.duplicates);
    updateKey();  // once author, year and theme are known, the box always carries that key (e.g. after a paste)
    guessPlace();  // where it likely belongs
    autoFindPdf();  // pasted or typed BibTeX: its PDF too
  }, delay);
}
$("#bib").addEventListener("input", () => syncFromBib());
// ...and the inputs write into the BibTeX: DOI, title and year (author part and theme only make the key)
$("#ident").addEventListener("input", () => {
  const v = $("#ident").value.trim(), d = idsFromText(v).doi;
  if (d) setBibField("doi", d); else if (!v) setBibField("doi", "");  // an arXiv ID or a URL: Look up fetches its record
  syncFromBib(600);
});
$("#year").addEventListener("input", () => { setBibField("year", $("#year").value.trim()); syncFromBib(600); });
$("#pdffile").onchange = async () => {
  const f = $("#pdffile").files[0]; if (!f) return;
  const buf = await f.arrayBuffer();
  pdfBytes = buf.slice(0);
  pdfTmp = (await api("tmp", { method: "POST", body: buf })).id;
  if (importQ) { readPdf(new Uint8Array(buf)).catch(() => {}); return; }
  await detectFileKey([f.name]);
  await analyse(new Uint8Array(buf));
};
$("#save").onclick = async () => {
  $("#savemsg").textContent = "";
  const key = $("#key").textContent;
  if (!key || key === "—") return ($("#savemsg").innerHTML = '<span class="warn">Fill author, year and theme first.</span>');
  const p = fromBibText($("#bib").value);
  try {
    // a theme the category does not have yet: only when confirmed. The theme is the one in the key that is saved
    // (the typed text cleaned: "Digital Concrete" -> "Digital-Concrete"), as the server reads it.
    const theme = themeOfKey(p.key || key) || $("#theme").value.trim(), cat = $("#cat").value;
    if (theme && !themeList.some((t) => t.theme === theme)) {
      const near = themeList.find((t) => t.theme.toLowerCase() === theme.toLowerCase());
      if (!confirm(`“${theme}” is a new theme in ${cat}.${near ? `\n(There is already “${near.theme}”.)` : ""}\nCreate it?`)) return;
    }
    // looks like an entry already in the library: save it as a new one only when confirmed
    let force = false;
    if (dupList.length) {
      if (!confirm(`This looks like ${dupList.map((x) => x.key).join(", ")}, already in the library.\nSave it as a new entry anyway?`)) return;
      force = true;
    }
    const create = (force) => { const body = { category: $("#cat").value, bibtex: $("#bib").value, key: p.key || key, force };
      return pdfTmp ? postWithPdf("entry/create", body) : post("entry/create", { ...body, pdf_tmp: null }); };
    let r;
    try { r = await create(force); }
    catch (e) {  // the server found a duplicate the page had not shown
      if (force || !/^Duplicate of /.test(e.message) || !confirm(`${e.message.replace(/^Duplicate of /, "This looks like ")}, already in the library.\nSave it as a new entry anyway?`)) throw e;
      r = await create(true);
    }
    if (importQ) { markRecent(r.key); return importNext(true, themeOfKey(r.key)); }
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
  $("#src").textContent = params.get("cleanup") ? `Library folder: ${params.get("cleanup")} (moved to .trash once saved)` : srcUrl;
  $("#src").title = srcUrl || "";
  if (pdfTmp) $("#pickpdf").hidden = true;  // the PDF came with the page  // the whole URL when it is cut to three lines
  await loadCategories();
  $("#bib").value = toBib();
  showType();
  if (importQ) return startImportEntry();
  const base = (u) => { try { return decodeURIComponent(new URL(u).pathname.split("/").pop()); } catch { return ""; } };
  await detectFileKey([(params.get("cleanup") || "").split("/").pop(), base(srcUrl), params.get("title")]);
  applyDefaults();  // once the recent themes are in (not waited for)
  const fromUrl = idsFromText(srcUrl);
  if (pdfTmp) {
    const buf = await (await fetch("/tmp/" + pdfTmp)).arrayBuffer();
    pdfBytes = buf.slice(0);
    await analyse(new Uint8Array(buf));
  } else if (params.get("page")) {
    await fromPage(params.get("page"), fromUrl);
  } else if (fromUrl.doi || fromUrl.arxiv) {
    $("#ident").value = fromUrl.doi || fromUrl.arxiv; doLookup();
  }
})();

// ------------------------------------------------------------ a web page (no PDF): its own metadata
async function fromPage(id, fromUrl) {
  let m;
  try { m = await (await fetch("/tmp/" + id)).json(); }
  catch { return ($("#lookmsg").innerHTML = '<span class="warn">The page data has expired: add the page again from the extension.</span>'); }
  $("#bib").value = bibFromPage(m);
  syncFromBib(0);
  const doi = idsFromText(m.doi || "").doi || fromUrl.doi, arxiv = m.arxiv || fromUrl.arxiv;
  if (doi || arxiv) {  // a registered record is better than the page's tags; the page's BibTeX stays if it fails
    $("#ident").value = doi || arxiv;
    await doLookup();
    if (!/Found via/.test($("#lookmsg").textContent)) { $("#bib").value = bibFromPage(m); syncFromBib(0); }
  } else {
    $("#lookmsg").innerHTML = '<span class="ok">✓ From the page itself: check the fields</span>';
  }
}

function bibFromPage(m) {
  const clean = (v) => String(v || "").replace(/[{}]/g, "").replace(/\s+/g, " ").trim();
  // "Last, First" stays; "First Last" stays too (BibTeX reads both); "A and B" is the list form
  const authors = [...new Set((m.authors || []).map(clean).filter(Boolean))];
  const d = clean(m.date), year = (d.match(/\b(1[5-9]|20)\d{2}\b/) || [""])[0];
  const mm = d.match(/^\d{4}[-/](\d{1,2})/), months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
  const month = mm ? months[+mm[1] - 1] : "";
  const pages = m.firstpage ? clean(m.firstpage) + (m.lastpage ? "--" + clean(m.lastpage) : "") : "";
  const today = new Date().toISOString().slice(0, 10);
  let type = "misc";
  const f = { title: clean(m.title), author: authors.join(" and "), year, month };
  if (m.journal) { type = "article"; Object.assign(f, { journal: clean(m.journal), volume: clean(m.volume), number: clean(m.issue), pages }); }
  else if (m.conference) { type = "inproceedings"; Object.assign(f, { booktitle: clean(m.conference), pages }); }
  else if (m.thesis) { type = "phdthesis"; f.school = clean(m.institution); }
  else if (m.report) { type = "techreport"; f.institution = clean(m.institution); }
  else if (m.book) { type = "incollection"; Object.assign(f, { booktitle: clean(m.book), pages }); }
  else f.howpublished = clean(m.site);
  Object.assign(f, { publisher: type === "misc" ? "" : clean(m.publisher), doi: idsFromText(m.doi || "").doi || "",
                     url: m.url, urldate: today, abstract: clean(m.abstract) });
  const body = Object.entries(f).filter(([, v]) => v).map(([k, v]) => `\t${k} = {${v}}`).join(",\n");
  return `@${type}{—,\n${body}\n}`;
}

// ------------------------------------------------------------ link to an existing entry (no PDF yet)
let entries = [];  // every entry in the library (with .pdf when it has one)
let candTitles = [];  // titles / DOIs of the lookup's candidate records (no DOI in the PDF)
const words = (t) => new Set(String(t || "").toLowerCase().replace(/<[^>]+>|[{}\\]/g, "").match(/[a-z0-9]{3,}/g) || []);
// Dice coefficient on title words (symmetric: one shared word between a short and a long title stays low)
function sim(a, b) { const A = words(a), B = words(b); if (!A.size || !B.size) return 0; let n = 0; for (const w of A) if (B.has(w)) n++; return 2 * n / (A.size + B.size); }
const normDoi = (d) => String(d || "").toLowerCase().replace(/^https?:\/\/(dx\.)?doi\.org\//, "").trim();
function linkRow(x, sugg) {
  return `<div class="lrow${sugg ? " sugg" : ""}"><div class="lt"><b>${esc(x.key)}</b> · ${esc(x.category)}<span title="${esc(x.title)}">${esc(x.title)}</span></div>
    <button class="linkbtn" data-key="${esc(x.key)}"${x.pdf ? ` title="Has a PDF"` : ""}>${x.pdf ? "Replace PDF" : "Link PDF"}</button></div>`;
}
// the last entries used in the gallery (clicked, images viewed, PDF opened…) or saved / linked here, newest first;
// see markRecent in gallery.js. The first three are offered for linking, their themes as quick picks for a new entry.
async function showRecent() {
  let keys = [];
  try { keys = JSON.parse(localStorage.getItem("bg-recent") || "[]"); } catch {}
  const got = (await Promise.all(keys.map((k) => api("entry?key=" + encodeURIComponent(k)).catch(() => null)))).filter(Boolean);  // deleted or renamed: skip
  $("#linkrecent").innerHTML = got.length ? `<label>Recently used</label>` + got.slice(0, 3).map((x) => linkRow(x, false)).join("") : "";
  const seen = new Set(), themes = [];
  for (const x of got) {
    const id = x.category + "\t" + x.theme;
    if (x.theme && !seen.has(id)) { seen.add(id); themes.push(x); }
  }
  recentReady(themes);
  $("#themerecent").innerHTML = themes.length ? `<span class="muted">Recently used:</span>` + themes.slice(0, 4).map((x) =>
    `<button type="button" class="tchip" data-cat="${esc(x.category)}" data-theme="${esc(x.theme)}">${esc(x.theme)} <span class="c">· ${esc(x.category)}</span></button>`).join("") : "";
}
// a recent theme: its category and theme in one click
async function useTheme(cat, theme) {
  if ($("#cat").value !== cat && catList.some((c) => c.name === cat)) { $("#cat").value = cat; await loadThemes(); }
  $("#theme").value = theme;
  updateKey();
}
$("#themerecent").addEventListener("click", async (e) => {
  const b = e.target.closest(".tchip");
  if (!b) return;
  await useTheme(b.dataset.cat, b.dataset.theme);
  confirmPick();
});
// Defaults: category and theme of the most recent theme (within the category the page was opened for, if any),
// shown pale yellow until changed or picked. Not when the PDF's file name gave the key, or either was set already.
let recentReady;
const recentLoaded = new Promise((r) => { recentReady = r; });
const picked = { cat: false, theme: false };
function confirmPick(which = ["cat", "theme"]) { for (const w of which) { picked[w] = true; $("#" + w).classList.remove("dflt", "auto"); } }
$("#theme").addEventListener("input", () => confirmPick(["theme"]));
// a hint at the top of New entry while category / theme are still the yellow defaults or the orange guesses
function showDefaultHint() {
  $("#dflthint").hidden = !document.querySelector("#cat.dflt, #theme.dflt");
  $("#autohint").hidden = !document.querySelector("#cat.auto, #theme.auto");
}
new MutationObserver(showDefaultHint).observe($("#cat"), { attributes: true, attributeFilter: ["class"] });
new MutationObserver(showDefaultHint).observe($("#theme"), { attributes: true, attributeFilter: ["class"] });
async function applyDefaults() {
  const themes = await recentLoaded;
  if (fileKey || guessed || picked.cat || picked.theme || $("#theme").value) return;
  const want = params.get("category");
  const t = want ? themes.find((x) => x.category === want) : themes[0];
  if (!t) return;
  await useTheme(t.category, t.theme);
  if (!want) $("#cat").classList.add("dflt");
  $("#theme").classList.add("dflt");
}
// Guess: the category and theme of the entries in the library most like this paper (title, keywords, abstract,
// venue; see classify.py), shown orange until changed or picked. Only what the vote is clear about; the rest
// keeps its default. Not when the PDF's file name gave the key, nor over a pick by hand.
let guessSig = "", guessed = false;
async function guessPlace() {
  if (fileKey || (picked.cat && picked.theme)) return;
  const text = $("#bib").value, f = fromBibText(text).fields, title = plainBib(f.title);
  const within = picked.cat || params.get("category") ? $("#cat").value : "";  // a category chosen: the theme within it
  const sig = [title, plainBib(f.abstract).length, plainBib(f.keywords), plainBib(f.journal || f.booktitle), within].join("|");
  if (!title || sig === guessSig) return;
  guessSig = sig;
  let r;
  try { r = await post("suggest-place", { bibtex: text.replace(/@(\w+)\s*\{\s*—?\s*,/, "@$1{tmp,"), category: within }); } catch { return; }
  if (sig !== guessSig || fileKey) return;  // the page moved on meanwhile
  let changed = false;
  if (r.category && !within) {
    if ($("#cat").value !== r.category) { $("#cat").value = r.category; await loadThemes(); }
    $("#cat").classList.remove("dflt"); $("#cat").classList.add("auto");
    changed = true;
  }
  if (r.theme && !picked.theme) {
    $("#theme").value = r.theme;
    $("#theme").classList.remove("dflt"); $("#theme").classList.add("auto");
  } else if ((changed || within) && !picked.theme && !themeList.some((t) => t.theme === $("#theme").value)) {
    // the theme shown belongs to another category: a recent theme of this one (a default), or none
    const t = (await recentLoaded).find((x) => x.category === $("#cat").value);
    $("#theme").value = t ? t.theme : "";
    $("#theme").classList.remove("auto"); $("#theme").classList.toggle("dflt", !!t);
  }
  if (r.category || r.theme) {
    guessed = true;
    const sim = (r.similar || []).map(esc).join(", ");
    const why = r.named
      ? `“${esc(r.named.name.replace(/-/g, " "))}” is in the paper’s ${r.named.where === "title" ? "title or keywords" : "abstract"}${sim ? `; similar entries: ${sim}` : ""}`
      : `similar entries in the library${sim ? `: ${sim}` : ""}`;
    $("#autohint").innerHTML = `Orange fields were guessed (${why}). Please check them.`;
    showDefaultHint();
    updateKey();
  }
}
function markRecent(key) {  // as in gallery.js: an entry saved or linked here counts as used
  if (!key) return;
  try {
    const list = JSON.parse(localStorage.getItem("bg-recent") || "[]").filter((k) => k !== key);
    localStorage.setItem("bg-recent", JSON.stringify([key, ...list].slice(0, 20)));
  } catch {}
}
let promptDismissed = false;
// New entry folds away while the PDF looks like an entry already in the library, unless its header was clicked
let newTouched = false;
$("#newsec > summary").addEventListener("click", () => { newTouched = true; });
function foldNew(fold) {
  const sec = $("#newsec");
  if (fold) { sec.classList.add("auto-folded"); if (!newTouched) sec.open = false; $("#linkcard").open = true; }  // the match prompt is in there
  else if (sec.classList.contains("auto-folded")) { sec.classList.remove("auto-folded"); if (!newTouched) sec.open = true; }
}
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
  if (promptDismissed || !scored.length || !pdfTmp) { el.style.display = "none"; foldNew(false); return; }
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
  foldNew(true);
  $("#lp-no").onclick = () => { promptDismissed = true; el.style.display = "none"; newTouched = false; foldNew(false); $("#newsec").open = true; };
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
    if (importQ) { markRecent(r.key); return importNext(true, themeOfKey(r.key)); }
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

// ------------------------------------------------------------ finding the PDF of an entry that has none
// An open-access copy (the service asks arXiv, Semantic Scholar, Unpaywall, OpenAlex), by itself; when there is
// none it can download, the publisher's page to open (publishers check for bots: no automatic download there).
let findSig = "", oaLeft = [], foundDoi = "";  // foundDoi: what the service found from the title (no DOI in the BibTeX)
const bibDoi = () => ($("#bib").value.match(/\bdoi\s*=\s*[{"]\s*([^}"]+?)\s*[}"]/i) || [])[1] || "";
const bibTitle = () => ($("#bib").value.match(/\btitle\s*=\s*[{"](.+?)[}"]\s*,?\s*$/im) || [])[1] || "";
function findBox(html) { $("#findpdf").innerHTML = html; $("#findpdf").hidden = false; }
async function usePdfTmp(tmp, label) {
  pdfTmp = tmp;
  const buf = await (await fetch("/tmp/" + tmp)).arrayBuffer();
  pdfBytes = buf.slice(0);
  $("#src").textContent = label;
  $("#findpdf").hidden = true;
  readPdf(new Uint8Array(buf)).catch(() => {});  // the preview; the BibTeX is already there
  showDups(dupList);  // its "link this PDF" buttons
}
async function autoFindPdf() {
  if (pdfTmp) return;
  await new Promise((r) => setTimeout(r, 50));  // the BibTeX box has been filled
  const sig = bibDoi() || bibTitle();
  if (!sig || sig === findSig) return;
  findSig = sig;
  $("#doisugg").innerHTML = "";
  findBox("Looking for an open-access PDF…");
  let r;
  try { r = await post("pdf/find-oa", { bibtex: $("#bib").value }); }
  catch (e) { return findOffer(`Could not look for a PDF: ${esc(e.message)}`); }
  if (sig !== findSig || pdfTmp) return;  // the page moved on meanwhile
  if (r.doi && !bibDoi()) offerDoi(r.doi);
  if (r.tmp) return usePdfTmp(r.tmp, `Open-access PDF (${r.source}): ${r.url}`);
  oaLeft = (r.tried || []).map((x) => x.url);
  foundDoi = bibDoi() ? "" : (r.doi || "");
  findOffer(oaLeft.length ? `Open-access links found, but none could be downloaded here (${oaLeft.length}).` : "No open-access PDF found.");
}
// The BibTeX had no DOI and the service found it from the exact title: offer that DOI's full record
// (same key; the DOI's fields in place of the pasted ones), or only the DOI, or nothing.
async function offerDoi(doi) {
  const placeholder = /@(\w+)\s*\{\s*—\s*,/.test($("#bib").value);
  let r;
  try { r = await post("entry/replace-doi", { bibtex: $("#bib").value.replace(/@(\w+)\s*\{\s*—?\s*,/, "@$1{tmp,"), doi }); }
  catch { return; }
  if (bibDoi()) return;  // a DOI was typed meanwhile
  const bib = placeholder ? r.bibtex.replace(/^(@\w+\{)tmp,/, "$1—,") : r.bibtex;
  const get = (k) => (bib.match(new RegExp(`\\b${k}\\s*=\\s*[{"](.+?)[}"]\\s*,?\\s*$`, "im")) || [])[1] || "";
  const where = [get("journal") || get("booktitle") || get("publisher"), get("year")].filter(Boolean).join(", ");
  $("#doisugg").innerHTML = `<div class="msg">Found this paper’s DOI from its title: <b>${esc(doi)}</b>${where ? ` (${esc(where)})` : ""}.
Replace the BibTeX with the DOI’s record (${esc(r.source || "Crossref")})? The key stays.
<button id="doiuse">Replace the BibTeX</button><button id="doiadd">Only add the DOI</button><button id="doino">No</button>
<details><summary>Show the DOI’s record</summary><pre>${esc(bib)}</pre></details></div>`;
  const apply = (text) => {
    findSig = doi;  // the same paper: no new search
    $("#bib").value = text;
    $("#ident").value = doi;
    $("#doisugg").innerHTML = "";
    syncFromBib(0);
  };
  $("#doiuse").onclick = () => apply(bib);
  $("#doiadd").onclick = () => { findSig = doi; setBibField("doi", doi); $("#ident").value = doi; $("#doisugg").innerHTML = ""; syncFromBib(0); };
  $("#doino").onclick = () => ($("#doisugg").innerHTML = "");
}
// Nothing the service could download: the publisher's page (and a free link the publisher's bot check kept from
// the service) open in a new tab; there the user downloads the PDF with their own access and picks it below.
function findOffer(text) {
  const doi = bibDoi() || foundDoi;
  if (foundDoi && !bibDoi()) text += ` <span class="muted">(DOI from the title: ${esc(foundDoi)})</span>`;
  const btns = [
    doi ? `<button data-open="https://doi.org/${esc(doi.split("/").map(encodeURIComponent).join("/"))}" title="Opens in a new tab: sign in there if needed (e.g. your university's access) and download the PDF">Open the publisher’s page</button>` : "",
    oaLeft[0] ? `<button data-open="${esc(oaLeft[0])}" title="A free copy the service could not download (the site checks for bots): it opens in your browser">Open the free PDF</button>` : "",
  ].join("");
  const how = `There, click the BibGallery extension and its red <b>⬇ Save … PDF</b> button: a new New entry page opens with the PDF and its record (DOI, BibTeX)${importQ ? "; then Skip this entry here" : "; this page can be closed"}. Or download the PDF and pick it below.`;
  findBox(`${text}${btns ? `<br>${btns}<br><span class="muted">${how}</span>` : ""}`);
  $("#findpdf").querySelectorAll("[data-open]").forEach((b) => (b.onclick = () => window.open(b.dataset.open, "_blank")));
}

// ------------------------------------------------------------ importing a .bib file, one entry at a time
$("#importlink").onclick = (e) => { e.preventDefault(); e.stopPropagation(); location.href = "/import"; };  // in the summary: no fold
function importBar(html) { $("#importbar").innerHTML = html; $("#importbar").hidden = false; $("#importlink").hidden = true; }
async function startImportEntry() {
  const q = importQ, it = q.items[q.i];
  if (!it) return importFinished();
  importBar(`<span class="it">Importing <b>${esc(q.file)}</b>: entry ${q.i + 1} of ${q.items.length}${q.added || q.skipped ? ` (${q.added} saved, ${q.skipped} skipped)` : ""}</span>
    <button id="imskip" title="Leave this entry out and go to the next">Skip</button><button id="imstop" title="End the import here">Stop</button>`);
  $("#imskip").onclick = () => importNext(false);
  $("#imstop").onclick = () => importFinished(true);
  if (q.cat && catList.some((c) => c.name === q.cat)) {  // the previous entry's category and theme
    if ($("#cat").value !== q.cat) { $("#cat").value = q.cat; await loadThemes(); }
    if (q.theme) $("#theme").value = q.theme;
    guessed = true;  // no recent-theme default over them; a guess for this entry still replaces them
  } else applyDefaults();
  if (it.tmp) return startImportPdf(it);
  $("#bib").value = it.bibtex;
  syncFromBib(0);
  autoFindPdf();
}
// one of several PDFs picked on the import page: as if it had been picked here
async function startImportPdf(it) {
  pdfTmp = it.tmp;
  $("#src").textContent = it.name;
  $("#pickpdf").hidden = true;
  $("#linkcard").style.display = "";
  let buf;
  try { buf = await (await fetch("/tmp/" + it.tmp)).arrayBuffer(); }
  catch { return importBar(`<span class="it warn">${esc(it.name)}: the uploaded copy is gone (older than a day?). Skip it and pick it again.</span><button id="imskip">Skip</button>`), ($("#imskip").onclick = () => importNext(false)); }
  pdfBytes = buf.slice(0);
  await detectFileKey([it.name]);
  await analyse(new Uint8Array(buf));
}
function importNext(saved, theme) {
  const q = importQ;
  if (saved) { q.added++; q.cat = $("#cat").value; q.theme = theme || $("#theme").value.trim(); } else q.skipped++;
  q.i++;
  sessionStorage.setItem("bg-import", JSON.stringify(q));
  location.reload();  // a clean page for the next entry
}
function importFinished(stopped = false) {
  const q = importQ, left = q.items.length - q.i;
  sessionStorage.removeItem("bg-import");
  importQ = null;
  const cat = q.cat ? ` · <a href="/c/${encodeURIComponent(q.cat)}">open ${esc(q.cat)}</a>` : "";
  importBar(`<span class="it">${stopped ? "Import stopped" : "Import finished"}: <b>${q.added}</b> saved, ${q.skipped} skipped${stopped && left ? `, ${left} not done` : ""} (${esc(q.file)})${cat}</span>`);
  history.replaceState(null, "", "/new");
  $("#bib").value = ""; fields = {}; $("#bib").value = toBib();
}

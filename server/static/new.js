// New-entry page. Query params: tmp=<uploaded pdf id>, url=<source url>, title=<tab title>, category=<preselect>
import * as pdfjsLib from "/static/pdfjs/build/pdf.mjs";
pdfjsLib.GlobalWorkerOptions.workerSrc = "/static/pdfjs/build/pdf.worker.mjs";

const $ = (s) => document.querySelector(s);
const params = new URLSearchParams(location.search);
let pdfTmp = params.get("tmp");
const srcUrl = params.get("url") || "";
let fields = {};
let dupList = [];

async function api(path, opts = {}) {
  const r = await fetch("/api/" + path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
const post = (p, b) => api(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// After a save/link, this tab becomes the stored PDF in the BibGallery reader.
function openStored(r) {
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
  return `@${$("#etype").value}{${key},\n${lines.join(",\n")}\n}\n`;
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
    if (!a || !y || !t) { $("#key").textContent = "—"; $("#bib").value = toBib(); return; }
    const r = await api(`suggest-key?author=${encodeURIComponent(a)}&year=${encodeURIComponent(y)}&theme=${encodeURIComponent(t)}`);
    $("#key").textContent = r.key;
    $("#bib").value = toBib();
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
  $("#etype").value = r.entry_type || "article";
  if (![...$("#etype").options].some((o) => o.value === $("#etype").value)) $("#etype").add(new Option(r.entry_type)), ($("#etype").value = r.entry_type);
  $("#author").value = r.author_part || "";
  $("#year").value = r.year || "";
  showDups(r.duplicates);
  $("#cands").innerHTML = "";
  updateKey();
}

async function doLookup() {
  const raw = $("#ident").value.trim();
  const ids = idsFromText(raw);
  if (!ids.doi && !ids.arxiv && /^\d{4}\.\d{4,5}/.test(raw)) ids.arxiv = raw;
  $("#lookmsg").textContent = "Looking up…";
  try {
    const r = await post("lookup", { ...ids, title: $("#titleguess").value });
    if (r.result) {
      $("#lookmsg").innerHTML = `<span class="ok">✓ Found via ${esc(r.result.source)}</span>`;
      applyResult(r.result);
    } else if (r.candidates.length) {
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
$("#etype").onchange = () => ($("#bib").value = toBib());
$("#bib").addEventListener("change", () => {
  const p = fromBibText($("#bib").value);
  if (p.fields && Object.keys(p.fields).length) fields = p.fields;
  if (p.type) $("#etype").value = p.type;
});
$("#parse").onclick = async () => {
  try { const r = await post("parse-bibtex", { bibtex: $("#paste").value }); applyResult(r); $("#lookmsg").innerHTML = '<span class="ok">✓ Using pasted BibTeX</span>'; }
  catch (e) { alert(e.message); }
};
$("#pdffile").onchange = async () => {
  const f = $("#pdffile").files[0]; if (!f) return;
  const buf = await f.arrayBuffer();
  pdfTmp = (await api("tmp", { method: "POST", body: buf })).id;
  await analyse(new Uint8Array(buf));
};
$("#save").onclick = async () => {
  $("#savemsg").textContent = "";
  const key = $("#key").textContent;
  if (!key || key === "—") return ($("#savemsg").innerHTML = '<span class="warn">Fill author, year and theme first.</span>');
  const p = fromBibText($("#bib").value);
  try {
    const r = await post("entry/create", {
      category: $("#cat").value, bibtex: $("#bib").value, key: p.key || key,
      pdf_tmp: pdfTmp, force: $("#force").checked,
    });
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
  $("#src").textContent = srcUrl ? "From: " + srcUrl : "";
  await loadCategories();
  $("#bib").value = toBib();
  const fromUrl = idsFromText(srcUrl);
  if (pdfTmp) {
    const buf = await (await fetch("/tmp/" + pdfTmp)).arrayBuffer();
    await analyse(new Uint8Array(buf));
  } else if (fromUrl.doi || fromUrl.arxiv) {
    $("#ident").value = fromUrl.doi || fromUrl.arxiv; doLookup();
  }
})();

// ------------------------------------------------------------ link to an existing entry (no PDF yet)
let noPdf = [];
const words = (t) => new Set(String(t || "").toLowerCase().replace(/<[^>]+>|[{}\\]/g, "").match(/[a-z0-9]{3,}/g) || []);
// Dice coefficient on title words (symmetric: one shared word between a short and a long title stays low)
function sim(a, b) { const A = words(a), B = words(b); if (!A.size || !B.size) return 0; let n = 0; for (const w of A) if (B.has(w)) n++; return 2 * n / (A.size + B.size); }
const normDoi = (d) => String(d || "").toLowerCase().replace(/^https?:\/\/(dx\.)?doi\.org\//, "").trim();
function linkRow(x, sugg) {
  return `<div class="lrow${sugg ? " sugg" : ""}"><div class="lt"><b>${esc(x.key)}</b> · ${esc(x.category)}<span title="${esc(x.title)}">${esc(x.title)}</span></div>
    <button class="linkbtn" data-key="${esc(x.key)}">Link PDF</button></div>`;
}
let promptDismissed = false;
function suggestLinks(f) {
  if (!pdfTmp || !noPdf.length) return;
  const doi = normDoi(f?.doi), titles = [f?.title, $("#titleguess").value].filter(Boolean);
  const scored = noPdf.map((x) => ({ x, doi: !!(doi && normDoi(x.doi) === doi),
      s: (doi && normDoi(x.doi) === doi) ? 2 : Math.max(0, ...titles.map((t) => sim(t, x.title))) }))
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
    <div class="q">Is this <b>${esc(x.key)}</b>? It is already in <i>${esc(x.category)}</i> but has no PDF yet.</div>
    <div class="t">${esc(x.title)}${x.year ? " (" + esc(x.year) + ")" : ""}</div>
    <div class="why">${why}</div>
    <div class="acts"><button class="primary linkbtn" data-key="${esc(x.key)}">Link PDF to ${esc(x.key)}</button>
      <button id="lp-no">No, it's a new paper</button></div>
    ${scored.length > 1 ? `<div class="others">Or: ${scored.slice(1).map((o) => `<a class="linkbtn" data-key="${esc(o.x.key)}">${esc(o.x.key)}</a>`).join(" · ")}</div>` : ""}`;
  el.style.display = "";
  $("#lp-no").onclick = () => { promptDismissed = true; el.style.display = "none"; };
}
function searchLinks() {
  const q = $("#linkq").value.trim().toLowerCase();
  if (!q) return ($("#linkres").innerHTML = "");
  const terms = q.split(/\s+/);
  const hits = noPdf.filter((x) => { const h = `${x.key} ${x.title} ${x.author} ${x.year} ${x.category}`.toLowerCase(); return terms.every((t) => h.includes(t)); }).slice(0, 12);
  $("#linkres").innerHTML = hits.map((x) => linkRow(x, false)).join("") || '<div class="muted">No entry without a PDF matches.</div>';
}
async function linkTo(key) {
  const has = !noPdf.some((x) => x.key === key);
  if (!confirm(has ? `${key} already has a PDF.\nReplace it with this one? (the old PDF goes to .trash)` : `Link this PDF to ${key}?`)) return;
  try {
    const r = await post("entry/attach-tmp", { key, pdf_tmp: pdfTmp });
    pdfTmp = null;
    if (openStored(r)) return;
    const view = `/view/${encodeURIComponent(r.category)}/${encodeURIComponent(r.pdf)}`;
    const html = `<div class="ok">✓ Linked to <b>${esc(r.key)}</b> as “${esc(r.pdf)}”.\n<a href="${view}">open in reader (screenshots)</a> · <a href="/c/${encodeURIComponent(r.category)}#${encodeURIComponent(r.theme)}">open gallery</a></div>`;
    $("#linkmsg").innerHTML = html; $("#savemsg").innerHTML = html;
    $("#linkprompt").innerHTML = html; $("#linkprompt").style.display = "";
    $("#save").disabled = true;
    document.querySelectorAll(".linkbtn").forEach((b) => (b.disabled = true));
  } catch (e) { $("#linkmsg").innerHTML = `<span class="warn">${esc(e.message)}</span>`; }
}
document.addEventListener("click", (e) => { const b = e.target.closest(".linkbtn"); if (b) { e.preventDefault(); linkTo(b.dataset.key); } });
$("#linkq").addEventListener("input", searchLinks);
async function initLinks() {
  noPdf = await api("no-pdf");
  const show = () => { $("#linkcard").style.display = pdfTmp ? "" : "none"; suggestLinks(fields); };
  show();
  $("#pdffile").addEventListener("change", () => setTimeout(show, 500));
  $("#titleguess").addEventListener("change", () => suggestLinks(fields));
}
initLinks();

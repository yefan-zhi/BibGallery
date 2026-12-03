// Import a .bib file: one by one on the New entry page (the queue rides in sessionStorage "bg-import", see new.js),
// or all at once into one category (POST import/all).
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
async function api(path, opts = {}) {
  const r = await fetch("/api/" + path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
const post = (p, b) => api(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });

let text = "", fileName = "", plan = null;
const off = new Set();  // entries left out of "all at once" (by index in the file)

$("#file").onchange = async () => {
  const f = $("#file").files[0];
  if (!f) return;
  fileName = f.name;
  text = await f.text();
  $("#filemsg").textContent = "Reading…";
  try {
    const p = await post("import/plan", { bibtex: text });
    const n = p.entries.length;
    if (!n) throw new Error("No BibTeX entry found in this file.");
    const dups = p.entries.filter((x) => x.duplicates.length || x.dup_in_file != null).length;
    $("#filemsg").innerHTML = `<span class="ok">✓ ${esc(fileName)}: ${n} ${n === 1 ? "entry" : "entries"}</span>`
      + (dups ? ` · ${dups} look like entries already in the library (or earlier in the file)` : "")
      + (p.failed ? `\n<span class="warn">${p.failed} block(s) could not be read (check braces); they are left out.</span>` : "");
    $("#modes").hidden = false;
    $("#allcard").hidden = true;
    off.clear(); openGroups.clear(); plan = null;
  } catch (e) {
    $("#filemsg").innerHTML = `<span class="warn">${esc(e.message)}</span>`;
    $("#modes").hidden = $("#allcard").hidden = true;
  }
};

// the mode card only picks the mode; Start begins it
const mode = () => document.querySelector("input[name=mode]:checked").value;
$("#start").onclick = () => (mode() === "all" ? startAll() : startOne());
$("#back").onclick = () => { $("#allcard").hidden = true; $("#modes").hidden = false; };

// ---- one by one: hand the entries to the New entry page
async function startOne() {
  const p = await post("import/plan", { bibtex: text });
  sessionStorage.setItem("bg-import", JSON.stringify({
    file: fileName, i: 0, added: 0, skipped: 0, cat: null, theme: null,
    items: p.entries.map((x) => ({ bibtex: x.bibtex, title: x.title })),
  }));
  location.href = "/new?import=1";
}

// ---- all at once: settings, then an overview of the entries grouped (new / in the library / repeated in the file)
function startAll() {
  $("#modes").hidden = true;
  $("#allcard").hidden = false;
  $("#allmsg").textContent = "";
  refreshPlan();
}

// ---- all at once
async function loadCats() {
  const cats = await api("categories");
  const want = new URLSearchParams(location.search).get("category");
  $("#cat").innerHTML = cats.map((c) => `<option${c.name === want ? " selected" : ""}>${esc(c.name)}</option>`).join("")
    + '<option value="">＋ New category…</option>';
  await loadThemes();
}
async function loadThemes() {
  const cat = $("#cat").value;
  const list = cat ? await api("themes?category=" + encodeURIComponent(cat)) : [];
  $("#themes").innerHTML = list.map((t) => `<option value="${esc(t.theme)}">`).join("");
}
$("#cat").onchange = async () => {
  if (!$("#cat").value) {
    const name = prompt("New category name (e.g. Shell-Structures):")?.trim();
    if (name && confirm(`Create the new category “${name}”?`)) {
      try { const r = await post("category/create", { name }); await loadCats(); $("#cat").value = r.name; }
      catch (e) { alert(e.message); }
    }
    if (!$("#cat").value) $("#cat").selectedIndex = 0;
  }
  await loadThemes();
  refreshPlan();
};

let planTimer, planSeq = 0;
function refreshPlan(delay = 0) {
  clearTimeout(planTimer);
  planTimer = setTimeout(async () => {
    const my = ++planSeq;
    const keep = document.querySelector("input[name=keys]:checked").value === "keep";
    let p;
    try { p = await post("import/plan", { bibtex: text, category: $("#cat").value, theme: $("#theme").value, keep_keys: keep }); }
    catch (e) { $("#plan").innerHTML = `<div class="msg warn">${esc(e.message)}</div>`; return; }
    if (my !== planSeq) return;
    if (!plan) p.entries.forEach((x) => { if (x.duplicates.length || x.dup_in_file != null) off.add(x.i); });  // left out by default
    plan = p;
    drawPlan();
  }, delay);
}
$("#theme").addEventListener("input", () => refreshPlan(300));
document.querySelectorAll("input[name=keys]").forEach((r) => r.addEventListener("change", () => refreshPlan()));

const GROUPS = [
  { id: "new", title: "New", test: (x) => !x.duplicates.length && x.dup_in_file == null },
  { id: "lib", title: "Already in the library", dup: true, test: (x) => x.duplicates.length > 0 },
  { id: "file", title: "Repeated in the file", dup: true, test: (x) => !x.duplicates.length && x.dup_in_file != null },
];
const openGroups = new Set();  // all folded at first; kept open across redraws (theme typed, ticks changed)
function drawPlan() {
  const row = (x) => {
    const note = x.duplicates.length ? `≈ ${x.duplicates.join(", ")}` : x.dup_in_file != null ? `= entry ${x.dup_in_file + 1}` : "";
    const sub = [x.author, x.year].filter(Boolean).join(" · ");
    return `<tr class="${off.has(x.i) ? "off" : ""}" data-i="${x.i}" title="${esc([x.title, sub, note, x.kept ? "the file’s own key, kept" : ""].filter(Boolean).join("\n"))}">
      <td class="c"><input type="checkbox" ${off.has(x.i) ? "" : "checked"}></td>
      <td class="k">${esc(x.key)}</td>
      <td class="t">${esc(x.title) || '<span class="muted">(no title)</span>'}${note ? `<span class="note">${esc(note)}</span>` : ""}<span class="muted">${esc(sub)}</span></td></tr>`;
  };
  const parts = GROUPS.map((g) => ({ g, xs: plan.entries.filter(g.test) })).filter((p) => p.xs.length);
  const n = plan.entries.length - off.size, count = (id) => parts.find((p) => p.g.id === id)?.xs.length || 0;
  $("#plan").innerHTML = (plan.new_theme ? `<div class="msg warn">“${esc(plan.theme)}” is a new theme in ${esc($("#cat").value)}.</div>` : "")
    + `<div class="summary"><b>${plan.entries.length}</b> entries: <b>${count("new")}</b> new`
    + (count("lib") ? `, <b>${count("lib")}</b> already in the library` : "")
    + (count("file") ? `, <b>${count("file")}</b> repeated in the file` : "")
    + `. <b>${n}</b> ticked to import.${count("lib") + count("file") ? " Duplicates are not ticked." : ""}</div>`
    + parts.map(({ g, xs }) => {
      const on = xs.filter((x) => !off.has(x.i)).length;
      return `<details class="grp${g.dup ? " dup" : ""}" data-g="${g.id}"${openGroups.has(g.id) ? " open" : ""}>
        <summary><b>${g.title}</b> ${xs.length}<span class="muted">${on} of ${xs.length} ticked</span>
          <span class="all" data-tick="${on === xs.length ? "none" : "all"}">${on === xs.length ? "untick all" : "tick all"}</span></summary>
        <table><tbody>${xs.map(row).join("")}</tbody></table></details>`;
    }).join("");
  $("#importall").textContent = `Import ${n} ${n === 1 ? "entry" : "entries"} into ${$("#cat").value}`;
  $("#importall").disabled = !n || !$("#cat").value;
}
$("#plan").addEventListener("toggle", (e) => {
  const d = e.target.closest?.("details[data-g]");
  if (d) d.open ? openGroups.add(d.dataset.g) : openGroups.delete(d.dataset.g);
}, true);
$("#plan").addEventListener("click", (e) => {
  const a = e.target.closest(".all");
  if (!a) return;
  e.preventDefault();  // not a fold / unfold
  const g = GROUPS.find((g) => g.id === a.closest("details").dataset.g);
  plan.entries.filter(g.test).forEach((x) => (a.dataset.tick === "all" ? off.delete(x.i) : off.add(x.i)));
  drawPlan();
});
$("#plan").addEventListener("change", (e) => {
  const tr = e.target.closest("tr[data-i]");
  if (!tr) return;
  const i = +tr.dataset.i;
  if (e.target.checked) off.delete(i); else off.add(i);
  drawPlan();
});

$("#importall").onclick = async () => {
  // no questions (a new theme is shown above the list), except for ticked entries already in the library
  const cat = $("#cat").value;
  const inLib = plan.entries.filter((x) => !off.has(x.i) && x.duplicates.length);
  if (inLib.length && !confirm(`${inLib.length} of the ticked entries look like entries already in the library:\n`
      + inLib.slice(0, 10).map((x) => `${x.key}  ≈ ${x.duplicates.join(", ")}`).join("\n")
      + (inLib.length > 10 ? `\n…and ${inLib.length - 10} more` : "") + "\n\nImport them as new entries anyway?")) return;
  $("#importall").disabled = true;
  try {
    const keep = document.querySelector("input[name=keys]:checked").value === "keep";
    const r = await post("import/all", { bibtex: text, category: cat, theme: $("#theme").value, keep_keys: keep, skip: [...off] });
    $("#allmsg").innerHTML = `<span class="ok">✓ Imported ${r.added.length} into ${esc(r.category)}${r.skipped ? `, ${r.skipped} left out` : ""}. <a href="/c/${encodeURIComponent(r.category)}">Open the gallery</a></span>`;
    if ($("#findoa").checked && r.added.length) await findOpenAccess(r.added, r.category);
  } catch (e) {
    $("#allmsg").innerHTML = `<span class="warn">${esc(e.message)}</span>`;
    $("#importall").disabled = false;
  }
};

// After "all at once": an open-access PDF for each imported entry, one at a time (the page must stay open)
async function findOpenAccess(keys, category) {
  let found = 0, done = 0;
  const line = document.createElement("div");
  line.className = "msg";
  $("#allmsg").after(line);
  const show = (end) => (line.innerHTML = end
    ? `<span class="ok">✓ Open-access PDFs: ${found} of ${keys.length} found.</span>${found < keys.length ? " The others: attach their PDFs in the gallery." : ""}`
    : `Looking for open-access PDFs: ${done} of ${keys.length} (${found} found)… keep this page open.`);
  show();
  for (const key of keys) {
    try { if ((await post("entry/find-oa", { key })).found) found++; } catch {}
    done++; show();
  }
  show(true);
}

// ---- several PDFs: uploaded, then one by one on the New entry page (the same queue as one-by-one BibTeX)
$("#pdfs").onchange = () => {
  const n = $("#pdfs").files.length;
  $("#pdfstart").disabled = !n;
  $("#pdfmsg").textContent = n ? `${n} PDF${n === 1 ? "" : "s"} picked.` : "";
};
$("#pdfstart").onclick = async () => {
  const files = [...$("#pdfs").files].filter((f) => /\.pdf$/i.test(f.name) || f.type === "application/pdf");
  if (!files.length) return;
  $("#pdfstart").disabled = true;
  const items = [];
  try {
    for (const [i, f] of files.entries()) {
      $("#pdfmsg").textContent = `Uploading ${i + 1} of ${files.length}: ${f.name}`;
      items.push({ tmp: (await api("tmp", { method: "POST", body: await f.arrayBuffer() })).id, name: f.name, title: f.name });
    }
  } catch (e) {
    $("#pdfmsg").innerHTML = `<span class="warn">${esc(e.message)}</span>`;
    $("#pdfstart").disabled = false;
    return;
  }
  sessionStorage.setItem("bg-import", JSON.stringify({
    file: `${items.length} PDF${items.length === 1 ? "" : "s"}`, i: 0, added: 0, skipped: 0, cat: null, theme: null, items,
  }));
  location.href = "/new?import=1";
};

loadCats();

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let settings = {};
let machineId = "";  // this computer, as the service names it

async function loadStatus() {
  const url = await serverUrl();
  try {
    const st = await api("status");
    $("#takeover").hidden = $("#takeovernote").hidden = !!st.writable;  // only offered while another machine writes
    $("#status").innerHTML = `<span class="good">● running</span> at <code>${esc(url)}</code> on <b>${esc(st.host)}</b> (${st.platform}) — `
      + (st.writable ? '<span class="good">this machine is the writer</span>' : `<span class="bad">read-only; writer is ${esc(st.lock?.host)} (last heartbeat ${new Date(st.lock?.heartbeat * 1000).toLocaleString()})</span>`)
      + `<br><span class="muted">Library: ${esc(st.library)}</span>`;
    $("#log").textContent = st.log.join("\n");
    settings = await api("settings");
    machineId = st.machine;
    $("#email").value = settings.crossref_email || "";
    $("#mynames").value = (settings.my_names || []).join(", ");
    $("#autoexport").checked = !!settings.auto_export;
    $("#autostar").checked = settings.auto_star_new !== false;
    $("#expinternal").checked = !!settings.export_internal;
    $("#expabstract").checked = !!settings.export_abstract;
    $("#expnotes").checked = !!settings.export_notes;
    $("#autoupdate").checked = settings.check_updates !== false;
    $("#statichtml").checked = !!settings.static_html;
    showUpdate(await api("update").catch(() => null));
    document.querySelectorAll("#completecheck [data-g]").forEach((c) => (c.checked = !!settings.complete_check?.[c.dataset.g]));
    $("#bibname").value = bibName();
    showBibFiles();
    renderRoots();
    renderExports();
    exportsDirty(false);
  } catch (e) {
    $("#status").innerHTML = `<span class="bad">● not reachable at <code>${esc(url)}</code>: ${esc(e.message)}</span>`;
  }
}

// the merged exports: <name>.bib (UTF-8) and <name>_latex.bib (LaTeX-encoded)
const bibName = () => (settings.bib_name || "library").replace(/\.bib$/i, "");
const isLatex = (src) => src === "latex" || /_latex\.bib$/.test(src || "");
function showBibFiles() {
  const n = $("#bibname").value.trim().replace(/\.bib$/i, "") || "…";
  $("#bibfiles").textContent = `${n}.bib, ${n}_latex.bib`;
  document.querySelectorAll(".bibfile").forEach((el) => (el.textContent = bibName() + ".bib"));
  document.querySelectorAll(".bibfile-latex").forEach((el) => (el.textContent = bibName() + "_latex.bib"));
}
// sync roots: one column per cloud drive, one row per computer
const rootsOf = () => settings.sync_roots || [];
function renderRoots() {
  const roots = rootsOf(), machines = { ...(settings.machines || {}) };
  if (machineId && !machines[machineId]) machines[machineId] = "This computer";
  $("#rootsum").textContent = roots.length ? "· " + roots.map((r) => r.name || "(unnamed)").join(", ") : "· none";
  const ids = Object.keys(machines).sort((a, b) => (b === machineId) - (a === machineId) || machines[a].localeCompare(machines[b]));
  $("#roots thead").innerHTML = roots.length ? `<tr><th>Computer</th>${roots.map((r, j) => `<th><span class="tgcell">
    <input type="text" class="rn" data-r="${j}" value="${esc(r.name)}" placeholder="Name, e.g. Box" aria-label="Sync root name">
    <button class="rmroot" data-r="${j}" title="Remove this sync root">Remove</button></span></th>`).join("")}<th></th></tr>` : "";
  $("#roots tbody").innerHTML = roots.length ? ids.map((m) => `<tr data-m="${esc(m)}">
    <td>${esc(machines[m])}${m === machineId ? ' <span class="muted">(this computer)</span>' : ""}</td>
    ${roots.map((r, j) => `<td><span class="tgcell"><input type="text" class="rp" data-r="${j}" value="${esc(r.roots?.[m] || "")}" placeholder="not set">
      ${m === machineId ? `<button class="pickroot" data-r="${j}" title="Choose the folder">Choose…</button>` : '<span class="slot"></span>'}</span></td>`).join("")}
    <td>${m === machineId ? "" : '<button class="rmmachine" title="Forget this computer">✕</button>'}</td></tr>`).join("") : "";
}
function readRoots() {
  const roots = rootsOf().map((r, j) => ({ name: $(`#roots .rn[data-r="${j}"]`)?.value.trim() ?? r.name, roots: {} }));
  document.querySelectorAll("#roots tbody tr").forEach((tr) => tr.querySelectorAll(".rp").forEach((inp) => {
    if (inp.value.trim()) roots[+inp.dataset.r].roots[tr.dataset.m] = inp.value.trim();
  }));
  return roots;
}
function readMachines() {
  const out = {};
  document.querySelectorAll("#roots tbody tr").forEach((tr) => (out[tr.dataset.m] = (settings.machines || {})[tr.dataset.m] || "This computer"));
  return Object.keys(out).length ? out : settings.machines || {};
}
// a picked absolute path -> [root name, the rest] when it lies under a root of any computer
function toRooted(path) {
  const norm = (p) => p.replace(/\\/g, "/").replace(/\/+$/, "");
  const n = norm(path);
  for (const r of readRoots()) for (const base of Object.values(r.roots)) {
    const b = norm(base), cmp = /^[a-z]:/i.test(b) ? (x) => x.toLowerCase() : (x) => x;
    if (b && (cmp(n) === cmp(b) || cmp(n).startsWith(cmp(b) + "/"))) return [r.name, n.slice(b.length + 1)];
  }
  return ["", path];
}
function renderExports() {
  const names = readRoots().map((r) => r.name);
  $("#exports tbody").innerHTML = (settings.exports || []).map((t, i) => `<tr data-i="${i}">
    <td><input type="checkbox" class="en" ${t.enabled !== false ? "checked" : ""}></td>
    <td><input type="text" class="nm" value="${esc(t.name)}"></td>
    <td><select class="src"><option value="bib"${isLatex(t.source) ? "" : " selected"}>${esc(bibName())}.bib</option><option value="latex"${isLatex(t.source) ? " selected" : ""}>${esc(bibName())}_latex.bib</option></select></td>
    <td style="width:55%"><span class="tgcell"><select class="rt" title="Relative to a sync root, or an absolute path">
      <option value="">Full path</option>${names.map((n) => `<option value="${esc(n)}"${t.root === n ? " selected" : ""}>${esc(n || "(unnamed)")}/</option>`).join("")}</select>
      <input type="text" class="tg" value="${esc(t.target)}" placeholder="a folder or a .bib file"><button class="pick" title="Choose a folder or an existing .bib file">Choose…</button></span></td>
    <td><button class="rm">✕</button></td></tr>`).join("");
}
function readExports() {
  return [...document.querySelectorAll("#exports tbody tr")].map((tr) => ({
    name: tr.querySelector(".nm").value, source: tr.querySelector(".src").value,
    root: tr.querySelector(".rt").value, target: tr.querySelector(".tg").value, enabled: tr.querySelector(".en").checked,
  }));
}
// structural edits: keep every unsaved value, then draw again
function keepEdits() { settings.sync_roots = readRoots(); settings.machines = readMachines(); settings.exports = readExports(); }
const show = (el, text) => ($(el).textContent = text);
// "Save list" turns red while the targets list has unsaved edits
const exportsDirty = (on) => $("#saveexports").classList.toggle("primary", on);
["input", "change"].forEach((ev) => ["#exports", "#roots"].forEach((t) => $(t).addEventListener(ev, () => exportsDirty(true))));
// renaming a sync root: the targets that use it follow
$("#roots").addEventListener("input", (e) => {
  if (!e.target.classList.contains("rn")) return;
  const j = +e.target.dataset.r, old = rootsOf()[j].name, exp = readExports();
  exp.forEach((t) => { if (t.root === old) t.root = e.target.value.trim(); });
  settings.sync_roots = readRoots(); settings.exports = exp; renderExports();
});
$("#roots").addEventListener("click", async (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.classList.contains("rmroot")) {
    const name = rootsOf()[+b.dataset.r].name;
    keepEdits();
    const used = settings.exports.filter((t) => t.root === name).length;
    if (used && !confirm(`${used} target(s) use ${name}. Remove it? They become full paths to fill in again.`)) return;
    settings.exports.forEach((t) => { if (t.root === name) t.root = ""; });
    settings.sync_roots.splice(+b.dataset.r, 1);
  } else if (b.classList.contains("rmmachine")) {
    keepEdits();
    const m = b.closest("tr").dataset.m;
    if (!confirm(`Forget ${settings.machines[m]} and its folders?`)) return;
    delete settings.machines[m];
    settings.sync_roots.forEach((r) => delete r.roots[m]);
  } else if (b.classList.contains("pickroot")) {
    const inp = b.parentElement.querySelector(".rp");
    const r = await apiPost("pick", { kind: "folder", start: inp.value }).catch((err) => alert(err.message));
    if (r?.path) { inp.value = r.path; exportsDirty(true); }
    return;
  } else return;
  renderRoots(); renderExports(); exportsDirty(true);
});
$("#addroot").onclick = () => {
  keepEdits();
  settings.sync_roots.push({ name: settings.sync_roots.length ? "" : "Box", roots: {} });
  renderRoots(); renderExports(); exportsDirty(true);
};
$("#autoexport").addEventListener("change", () => exportsDirty(true));

$("#takeover").onclick = async () => {
  if (!confirm("Make this machine the writer? Do this only if the other machine's service is off.")) return;
  await apiPost("lock/takeover", {}); loadStatus();
};
$("#exports").addEventListener("click", async (e) => {
  if (e.target.classList.contains("pick")) {
    const tr = e.target.closest("tr"), rt = tr.querySelector(".rt"), tg = tr.querySelector(".tg");
    const r = await apiPost("pick", { kind: "target" }).catch((err) => alert(err.message));
    if (!r?.path) return;
    const [root, rest] = toRooted(r.path);
    rt.value = root; tg.value = rest; exportsDirty(true);
    return;
  }
  if (!e.target.classList.contains("rm")) return;
  settings.exports = readExports(); settings.exports.splice(+e.target.closest("tr").dataset.i, 1); renderExports(); exportsDirty(true);
});
$("#addexport").onclick = () => { settings.exports = [...readExports(), { name: "", source: "bib", root: "", target: "", enabled: true }]; renderExports(); exportsDirty(true); };
$("#saveexports").onclick = async () => {
  try { settings = await apiPost("settings", { sync_roots: readRoots(), machines: readMachines(), exports: readExports(), auto_export: $("#autoexport").checked }); renderRoots(); renderExports(); exportsDirty(false); show("#exportout", "Saved."); }
  catch (e) { show("#exportout", e.message); }
};
$("#bibname").addEventListener("input", showBibFiles);
$("#savebibname").onclick = async () => {
  const exp = readExports(), roots = readRoots(), machines = readMachines();  // keep unsaved edits
  try {
    settings = await apiPost("settings", { bib_name: $("#bibname").value.trim() });
    Object.assign(settings, { exports: exp, sync_roots: roots, machines });
    $("#bibname").value = bibName(); showBibFiles(); renderRoots(); renderExports();
    $("#bibnamemsg").innerHTML = `<span class="good">Saved: wrote ${esc(bibName())}.bib and ${esc(bibName())}_latex.bib.</span>`;
  } catch (e) { $("#bibnamemsg").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
};
$("#exportnow").onclick = async () => {
  try { show("#exportout", (await apiPost("export", {})).messages.join("\n")); } catch (e) { show("#exportout", e.message); }
};
/* Selected bib from a paper: turned off for now (its card in options.html is commented out too)
$("#texfile").onchange = async () => {
  const f = $("#texfile").files[0]; if (!f) return;
  try {
    const r = await apiPost("extract-keys", { text: await f.text(), kind: f.name.endsWith(".typ") ? "typ" : "tex" });
    show("#texout", `${r.keys.length} keys found; wrote ${r.written.join(", ")}.\n` + (r.missing.length ? `Not in library (${r.missing.length}):\n  ${r.missing.join("\n  ")}` : "All keys found in the library."));
  } catch (e) { show("#texout", e.message); }
};
*/
$("#savenames").onclick = async () => {
  settings = await apiPost("settings", { my_names: $("#mynames").value.split(",").map((x) => x.trim()).filter(Boolean) });
  await apiPost("rebuild", {});
};
// completeness: which types can be incomplete; "Save" turns red while there are unsaved changes
$("#completecheck").addEventListener("change", () => { $("#savecomplete").classList.add("primary"); $("#completemsg").textContent = ""; });
$("#savecomplete").onclick = async () => {
  const check = {};
  document.querySelectorAll("#completecheck [data-g]").forEach((c) => (check[c.dataset.g] = c.checked));
  try {
    settings = await apiPost("settings", { complete_check: check });
    $("#savecomplete").classList.remove("primary");
    $("#completemsg").innerHTML = '<span class="good">Saved. Galleries update in a moment.</span>';
  } catch (e) { $("#completemsg").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
};
// fields exported (unticked: left out): saved at once (the exports are written again when automatic)
[["#expinternal", "export_internal"], ["#expabstract", "export_abstract"], ["#expnotes", "export_notes"]].forEach(([el, k]) => $(el).addEventListener("change", async () => {
  try {
    settings = await apiPost("settings", { [k]: $(el).checked });
    $("#dropmsg").innerHTML = `<span class="good">Saved${settings.auto_export ? " and exported" : "; use Export now"}.</span>`;
  } catch (e) { $(el).checked = !$(el).checked; $("#dropmsg").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
}));
$("#autostar").addEventListener("change", async () => {  // saved at once
  try {
    settings = await apiPost("settings", { auto_star_new: $("#autostar").checked });
    $("#autostarmsg").innerHTML = '<span class="good">Saved.</span>';
  } catch (e) { $("#autostarmsg").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
});
// updates: this copy against GitHub's main branch
function showUpdate(u) {
  if (!u) { $("#updateinfo").textContent = "Could not ask the service."; return; }
  const when = u.checked_at ? ` (checked ${new Date(u.checked_at * 1000).toLocaleString()})` : "";
  $("#updateinfo").innerHTML = u.error ? `This copy: <b>${esc(u.current)}</b>. <span class="bad">${esc(u.error)}</span>`
    : !u.latest ? `This copy: <b>${esc(u.current)}</b>. Not checked yet.`
    : u.newer ? updateHtml(u) + `<span class="muted">${esc(when)}</span>`
    : `<span class="good">Up to date</span>: <b>${esc(u.current)}</b>, the latest on GitHub is ${esc(u.latest)}${esc(when)}.`;
  $("#updatesum").innerHTML = u.newer ? `<span class="bad">${esc(u.latest)} is out</span>` : "";
  if (!u.error) chrome.action.setBadgeText({ text: u.enabled && u.newer ? "↑" : "" });  // the toolbar icon follows (background.js)
}
// the update notification opens this page at #updatesec: open that section
if (location.hash === "#updatesec") { $("#updatesec").open = true; $("#updatesec").scrollIntoView(); }
$("#checkupdate").onclick = async () => {
  $("#updateinfo").textContent = "Asking GitHub…";
  showUpdate(await api("update?force=1").catch((e) => ({ current: "?", error: e.message })));
};
$("#autoupdate").addEventListener("change", async () => {
  try { settings = await apiPost("settings", { check_updates: $("#autoupdate").checked }); }
  catch (e) { $("#autoupdate").checked = !$("#autoupdate").checked; alert(e.message); }
});
$("#statichtml").addEventListener("change", async () => {  // saved at once
  try {
    settings = await apiPost("settings", { static_html: $("#statichtml").checked });
    $("#staticmsg").innerHTML = `<span class="good">${settings.static_html ? "On: writing _html/ now." : "Off."}</span>`;
  } catch (e) { $("#statichtml").checked = !$("#statichtml").checked; $("#staticmsg").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
});
$("#saveemail").onclick = async () => { settings = await apiPost("settings", { crossref_email: $("#email").value.trim() }); };
$("#rebuild").onclick = async () => {
  try { const r = await apiPost("rebuild", {}); alert(r.messages.join("\n")); loadStatus(); } catch (e) { alert(e.message); }
};

$("#restart").onclick = async () => {
  $("#restart").disabled = true;
  try { await restartAndReload((t) => ($("#restartmsg").textContent = t), location.href); }
  catch (e) { $("#restartmsg").innerHTML = `<span class="bad">${esc(e.message)}</span>`; $("#restart").disabled = false; }
};
$("#openlib").onclick = async () => {
  try { await apiPost("library/open-folder", {}); } catch (e) { $("#restartmsg").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
};
$("#cleanup").onclick = () => chrome.tabs.create({ url: chrome.runtime.getURL("cleanup.html") });

// ---- Ask AI: add the BibGallery MCP server to Claude (Desktop, Code) / ChatGPT (Codex) on this computer
async function loadAI() {
  let s;
  try { s = await api("ai/setup"); } catch { return; }
  const where = (pairs) => pairs.filter(([, d]) => d.configured).map(([n]) => n);
  const claude = where([["Claude Desktop", s.claude_desktop], ["Claude Code CLI", s.claude_code]]);
  const anyClaude = s.claude_desktop.installed || s.claude_code.installed;
  $("#st-claude").innerHTML = claude.length ? `<span class="good">✓ Set up in ${esc(claude.join(" and "))}</span>`
    : anyClaude ? "Not set up" : "Claude Desktop and Claude Code CLI not found on this computer";
  $("#setup-claude").textContent = claude.length ? "Set up Claude again" : "Set up Claude";
  $("#rm-claude").hidden = !claude.length;
  const gpt = [s.codex.desktop && "ChatGPT Desktop", s.codex.cli && "Codex CLI"].filter(Boolean);
  $("#st-chatgpt").innerHTML = s.codex.configured
    ? `<span class="good">✓ Set up in ${esc(gpt.length ? gpt.join(" and ") : "~/.codex/config.toml (ChatGPT Desktop and Codex CLI not found yet)")}</span>`
    : s.codex.installed ? "Not set up" : "ChatGPT Desktop and Codex CLI not found on this computer (it can still be set up now)";
  $("#setup-chatgpt").textContent = s.codex.configured ? "Set up ChatGPT again" : "Set up ChatGPT";
  $("#rm-chatgpt").hidden = !s.codex.configured;
}
document.querySelectorAll("#setup-claude, #setup-chatgpt, .rm-ai").forEach((b) => (b.onclick = async () => {
  const install = !b.classList.contains("rm-ai");
  if (!install && !confirm(`Remove BibGallery from ${{ claude: "Claude Desktop and Claude Code CLI", chatgpt: "ChatGPT Desktop and Codex CLI" }[b.dataset.app]}?`)) return;
  b.disabled = true;
  try { show("#aiout", (await apiPost("ai/setup", { app: b.dataset.app, install })).messages.join("\n")); }
  catch (e) { show("#aiout", e.message); }
  b.disabled = false;
  loadAI();
}));
loadAI();
// tips on what to ask the AI: English / 中文, the last pick remembered
function showTips(lang) {
  document.querySelectorAll("#aitips .langtabs button").forEach((b) => b.classList.toggle("on", b.dataset.lang === lang));
  document.querySelectorAll("#aitips .tips").forEach((t) => (t.hidden = t.dataset.lang !== lang));
  localStorage.setItem("bg-aitips-lang", lang);
}
document.querySelectorAll("#aitips .langtabs button").forEach((b) => (b.onclick = () => showTips(b.dataset.lang)));
showTips(localStorage.getItem("bg-aitips-lang") || (navigator.language.startsWith("zh") ? "zh" : "en"));

$("#landing").onclick = () => openServer("/");
$("#version").textContent = "v" + chrome.runtime.getManifest().version;
loadStatus();

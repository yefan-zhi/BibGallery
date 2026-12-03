const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let settings = {};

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
    $("#boxroot").textContent = settings.box_root?.[st.platform] || "not set";
    $("#email").value = settings.crossref_email || "";
    $("#mynames").value = (settings.my_names || []).join(", ");
    $("#autoexport").checked = !!settings.auto_export;
    $("#bibname").value = bibName();
    showBibFiles();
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
function renderExports() {
  $("#exports tbody").innerHTML = (settings.exports || []).map((t, i) => `<tr data-i="${i}">
    <td><input type="checkbox" class="en" ${t.enabled !== false ? "checked" : ""}></td>
    <td><input type="text" class="nm" value="${esc(t.name)}"></td>
    <td><select class="src"><option value="bib"${isLatex(t.source) ? "" : " selected"}>${esc(bibName())}.bib</option><option value="latex"${isLatex(t.source) ? " selected" : ""}>${esc(bibName())}_latex.bib</option></select></td>
    <td style="width:55%"><input type="text" class="tg" value="${esc(t.target)}"></td>
    <td><button class="rm">✕</button></td></tr>`).join("");
}
function readExports() {
  return [...document.querySelectorAll("#exports tbody tr")].map((tr) => ({
    name: tr.querySelector(".nm").value, source: tr.querySelector(".src").value,
    target: tr.querySelector(".tg").value, enabled: tr.querySelector(".en").checked,
  }));
}
const show = (el, text) => ($(el).textContent = text);
// "Save list" turns red while the targets list has unsaved edits
const exportsDirty = (on) => $("#saveexports").classList.toggle("primary", on);
["input", "change"].forEach((ev) => $("#exports").addEventListener(ev, () => exportsDirty(true)));
$("#autoexport").addEventListener("change", () => exportsDirty(true));

$("#takeover").onclick = async () => {
  if (!confirm("Make this machine the writer? Do this only if the other machine's service is off.")) return;
  await apiPost("lock/takeover", {}); loadStatus();
};
$("#exports").addEventListener("click", (e) => {
  if (!e.target.classList.contains("rm")) return;
  settings.exports = readExports(); settings.exports.splice(+e.target.closest("tr").dataset.i, 1); renderExports(); exportsDirty(true);
});
$("#addexport").onclick = () => { settings.exports = [...readExports(), { name: "", source: "bib", target: `…/${bibName()}.bib`, enabled: true }]; renderExports(); exportsDirty(true); };
$("#saveexports").onclick = async () => {
  try { settings = await apiPost("settings", { exports: readExports(), auto_export: $("#autoexport").checked }); renderExports(); exportsDirty(false); show("#exportout", "Saved."); }
  catch (e) { show("#exportout", e.message); }
};
$("#bibname").addEventListener("input", showBibFiles);
$("#savebibname").onclick = async () => {
  const exp = readExports();  // keep unsaved edits of the targets list
  try {
    settings = await apiPost("settings", { bib_name: $("#bibname").value.trim() });
    settings.exports = exp;
    $("#bibname").value = bibName(); showBibFiles(); renderExports();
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

$("#landing").onclick = () => openServer("/");
$("#version").textContent = "v" + chrome.runtime.getManifest().version;
loadStatus();

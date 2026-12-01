const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let settings = {};

async function loadStatus() {
  $("#server").value = await serverUrl();
  try {
    const st = await api("status");
    $("#status").innerHTML = `<span class="good">● running</span> on <b>${esc(st.host)}</b> (${st.platform}) — `
      + (st.writable ? '<span class="good">this machine is the writer</span>' : `<span class="bad">read-only; writer is ${esc(st.lock?.host)} (last heartbeat ${new Date(st.lock?.heartbeat * 1000).toLocaleString()})</span>`)
      + `<br><span class="muted">Library: ${esc(st.library)}</span>`;
    $("#log").textContent = st.log.join("\n");
    settings = await api("settings");
    $("#boxroot").textContent = settings.box_root?.[st.platform] || "?";
    $("#email").value = settings.crossref_email || "";
    $("#mynames").value = (settings.my_names || []).join(", ");
    $("#autoexport").checked = !!settings.auto_export;
    renderExports();
  } catch (e) {
    $("#status").innerHTML = `<span class="bad">● not reachable: ${esc(e.message)}</span>`;
  }
}

function renderExports() {
  $("#exports tbody").innerHTML = (settings.exports || []).map((t, i) => `<tr data-i="${i}">
    <td><input type="checkbox" class="en" ${t.enabled !== false ? "checked" : ""}></td>
    <td><input type="text" class="nm" value="${esc(t.name)}"></td>
    <td><select class="src"><option${t.source === "yefan.bib" ? " selected" : ""}>yefan.bib</option><option${t.source === "yefan_latex.bib" ? " selected" : ""}>yefan_latex.bib</option></select></td>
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

$("#saveserver").onclick = async () => { await chrome.storage.sync.set({ server: $("#server").value.trim() }); loadStatus(); };
$("#takeover").onclick = async () => {
  if (!confirm("Make this machine the writer? Do this only if the other machine's service is off.")) return;
  await apiPost("lock/takeover", {}); loadStatus();
};
$("#exports").addEventListener("click", (e) => {
  if (!e.target.classList.contains("rm")) return;
  settings.exports = readExports(); settings.exports.splice(+e.target.closest("tr").dataset.i, 1); renderExports();
});
$("#addexport").onclick = () => { settings.exports = [...readExports(), { name: "", source: "yefan.bib", target: "YefanBox/…/yefan.bib", enabled: true }]; renderExports(); };
$("#saveexports").onclick = async () => {
  try { settings = await apiPost("settings", { exports: readExports(), auto_export: $("#autoexport").checked }); renderExports(); show("#exportout", "Saved."); }
  catch (e) { show("#exportout", e.message); }
};
$("#exportnow").onclick = async () => {
  try { show("#exportout", (await apiPost("export", {})).messages.join("\n")); } catch (e) { show("#exportout", e.message); }
};
$("#texfile").onchange = async () => {
  const f = $("#texfile").files[0]; if (!f) return;
  try {
    const r = await apiPost("extract-keys", { text: await f.text(), kind: f.name.endsWith(".typ") ? "typ" : "tex" });
    show("#texout", `${r.keys.length} keys found; wrote ${r.written.join(", ")}.\n` + (r.missing.length ? `Not in library (${r.missing.length}):\n  ${r.missing.join("\n  ")}` : "All keys found in the library."));
  } catch (e) { show("#texout", e.message); }
};
$("#health").onclick = () => chrome.tabs.create({ url: chrome.runtime.getURL("check.html") });
api("health").then((h) => {
  const n = Object.values(h).reduce((a, v) => a + v.length, 0);
  $("#healthcount").textContent = n ? `${n} problem(s) found` : "No problems found";
}).catch(() => {});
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
$("#cleanup").onclick = () => chrome.tabs.create({ url: chrome.runtime.getURL("cleanup.html") });
api("cleanup").then((r) => { $("#cleanupcount").textContent = r.items.length ? `${r.items.length} item(s) to clean up` : "Nothing to clean up"; }).catch(() => {});
async function showLastCheck() {
  const { cleanupLast } = await chrome.storage.local.get("cleanupLast");
  const alarm = await chrome.alarms.get("cleanup-check");
  $("#lastcheck").textContent = (cleanupLast ? `Last check ${new Date(cleanupLast.at).toLocaleString()}: ${cleanupLast.files + cleanupLast.multi + (cleanupLast.names || 0)} item(s).` : "")
    + (alarm ? ` Next ${new Date(alarm.scheduledTime).toLocaleString()}.` : "");
}
chrome.storage.sync.get({ cleanupReminder: true }).then(({ cleanupReminder }) => ($("#reminder").checked = cleanupReminder));
$("#reminder").onchange = async () => { await chrome.storage.sync.set({ cleanupReminder: $("#reminder").checked }); setTimeout(showLastCheck, 300); };
$("#checknow").onclick = async () => {
  const r = await chrome.runtime.sendMessage({ type: "cleanup-check", notify: true });
  if (!r) $("#lastcheck").textContent = "Service not reachable.";
  else if (!r.files && !r.multi) $("#lastcheck").textContent = "Checked: nothing to clean up.";
  else showLastCheck();
};
showLastCheck();

loadStatus();

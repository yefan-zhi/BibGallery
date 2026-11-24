const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function button(label, primary, onclick) {
  const b = document.createElement("button");
  b.textContent = label; if (primary) b.className = "primary";
  b.onclick = async () => {
    b.disabled = true; const old = b.textContent; b.textContent = "Working…";
    try { await onclick(); } catch (e) { msg(e.message, true); }
    b.disabled = false; b.textContent = old;
  };
  $("#actions").appendChild(b);
  return b;
}
function msg(text, bad) {
  let m = $("#actions .msg");
  if (!m) { m = document.createElement("div"); m.className = "msg"; $("#actions").appendChild(m); }
  m.textContent = text; m.classList.toggle("bad", !!bad);
}
const send = (m) => new Promise((res) => chrome.runtime.sendMessage(m, res));

async function init() {
  const base = await serverUrl();
  $("#tools").onclick = () => chrome.runtime.openOptionsPage();
  $("#newentry").onclick = () => openServer("/new");
  $("#q").addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.value.trim()) openServer("/search?q=" + encodeURIComponent(e.target.value.trim())); });
  let timer, seq = 0;
  const syncClear = () => ($("#qclear").hidden = !$("#q").value);
  $("#q").addEventListener("input", syncClear);
  $("#qclear").onclick = () => { $("#q").value = ""; syncClear(); $("#q").dispatchEvent(new Event("input")); $("#q").focus(); };
  $("#q").addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const q = $("#q").value.trim(), my = ++seq;
      if (!q) return ($("#results").innerHTML = "");
      const res = await api("search?q=" + encodeURIComponent(q)).catch(() => []);
      if (my !== seq) return;
      $("#results").innerHTML = res.slice(0, 10).map((v, i) => `<a data-i="${i}"><b>${esc(v.key)}</b><span>${esc(v.title)}</span></a>`).join("")
        + (res.length > 10 ? `<div class="more">${res.length - 10} more — press Enter for all</div>` : "")
        + (!res.length ? '<div class="more">No matches</div>' : "");
      $("#results").onclick = (e) => {
        const a = e.target.closest("a[data-i]"); if (!a) return;
        const v = res[+a.dataset.i];
        openServer(v.pdf ? "/view/" + encodeURIComponent(v.category) + "/" + encodeURIComponent(v.pdf)
                         : "/c/" + encodeURIComponent(v.category) + "#" + encodeURIComponent(v.theme));
      };
    }, 150);
  });
  setTimeout(() => $("#q").focus(), 50);

  let st;
  try {
    st = await api("status");
  } catch {
    $("#status").innerHTML = `<span class="bad">● Service not running at ${esc(base)}</span><br>Start it with <code>server/start_mac.command</code> (mac) or <code>server\\start_win.bat</code> (win), or install autostart (see README).`;
    $("#actions").remove();
    return;
  }
  $("#status").innerHTML = (st.writable ? '<span style="color:#2a9d3f">● Connected · writer</span>'
    : `<span class="bad">● Read-only</span> — ${esc(st.lock?.host)} holds the writer lock (Tools → take over)`)
    + (st.migrated ? "" : '<br><span class="bad">Library/ folder not created yet</span>');
  $("#cats").innerHTML = st.categories.map((c) => `<a data-c="${esc(c.name)}">${esc(c.name.replace(/-/g, " "))}<span>${c.entries}</span></a>`).join("")
    + `<a data-c=""><i>All categories</i><span></span></a>`;
  $("#cats").onclick = (e) => { const a = e.target.closest("a"); if (a) openServer(a.dataset.c ? "/c/" + encodeURIComponent(a.dataset.c) : "/"); };

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const url = realPdfUrl(tab?.url || "");
  if (url.startsWith(base + "/static/pdfjs/")) {
    msg("You're in the BibGallery reader: use ✂ Snip (bottom right) or Alt+S to screenshot a region.");
  } else if (url.startsWith("file://")) {
    if (!/\.pdf(?:$|[?#])/i.test(url)) return msg("Open a PDF to save or screenshot it.");
    const r = await api("resolve-file?path=" + encodeURIComponent(url));
    if (r.in_library && r.key) {
      const rel = r.category + "/" + r.file;
      button("✂ Open in BibGallery reader (region snip)", true, () => openServer("/view/" + rel.split("/").map(encodeURIComponent).join("/")));
      button("📷 Capture visible area → crop & save", false, async () => {
        const res = await send({ type: "capture", windowId: tab.windowId, pdf: rel });
        if (!res.ok) throw new Error(res.error);
        window.close();
      });
      msg(`${r.key} · ${r.category}`);
    } else if (r.in_library) {
      msg("This PDF is in the library folder but not linked to any entry. Use Tools → Library check → Link files.", true);
    } else {
      const allowed = await chrome.extension.isAllowedFileSchemeAccess();
      if (!allowed) return msg("To import local PDFs, enable “Allow access to file URLs” for BibGallery in chrome://extensions.", true);
      button("⬇ Import this local PDF into the library", true, () => savePdf(tab, url));
    }
  } else if (/^https?:/.test(url)) {
    const looksPdf = /\.pdf(?:$|[?#])|\/pdf\/|\/pdf$|pdfft|download/i.test(url);
    button("⬇ Save this PDF to the library", looksPdf, () => savePdf(tab, url));
    if (!looksPdf) msg("Works when this tab shows a PDF. (Saving from publisher landing pages comes later.)");
  }
}

async function savePdf(tab, url) {
  msg("Downloading PDF…");
  const res = await send({ type: "save-pdf", url, title: tab.title, tabId: tab.id });
  if (!res.ok) throw new Error(res.error);
  window.close();
}

init();

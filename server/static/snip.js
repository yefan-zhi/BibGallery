// Injected into the PDF.js viewer: region screenshot -> re-rendered at high DPI -> saved next to the PDF.
const DPI = 200;
const app = window.PDFViewerApplication;
const fileParam = new URLSearchParams(location.search).get("file") || "";
const REL = decodeURIComponent(fileParam).replace(/^\/files\//, ""); // "<Category>/<file>.pdf"

function toast(msg, ms = 3000) {
  const t = document.createElement("div"); t.className = "bg-toast"; t.innerHTML = msg;
  document.body.appendChild(t); setTimeout(() => t.remove(), ms);
}

const btn = document.createElement("button");
btn.id = "bg-snip"; btn.textContent = "✂ Snip"; btn.title = "Screenshot a region into the library (Alt+S)";
document.body.appendChild(btn);
const back = document.createElement("a");
back.id = "bg-back"; back.textContent = "▦ Gallery"; back.href = "/c/" + encodeURIComponent(REL.split("/")[0]);
back.target = "_blank";
document.body.appendChild(back);

// ---- star toggle
const starBtn = document.createElement("button");
starBtn.id = "bg-star"; starBtn.textContent = "☆ Star"; starBtn.style.display = "none";
document.body.appendChild(starBtn);
let entryKey = null, starred = false;
function paintStar() {
  starBtn.textContent = starred ? "★ Starred" : "☆ Star";
  starBtn.classList.toggle("on", starred);
  starBtn.title = (starred ? "Unstar " : "Star ") + entryKey + " (Alt+D)";
}
(async () => {
  try {
    const r = await (await fetch("/api/resolve-file?path=" + encodeURIComponent(REL))).json();
    if (!r.key) return;
    entryKey = r.key;
    showKey(entryKey);
    starred = !!(await (await fetch("/api/entry?key=" + encodeURIComponent(entryKey))).json()).star;
    paintStar(); starBtn.style.display = "";
  } catch (e) { console.warn(e); }
})();
// floating citation key; click to copy
function showKey(key) {
  const el = document.createElement("div");
  el.id = "bg-key"; el.textContent = key; el.title = "Click to copy the citation key";
  el.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(key); } catch {
      const t = document.createElement("textarea"); t.value = key; document.body.appendChild(t); t.select(); document.execCommand("copy"); t.remove();
    }
    toast("Copied <b>" + key + "</b>");
  });
  document.body.appendChild(el);
}
async function toggleStar() {
  if (!entryKey) return;
  const resp = await fetch("/api/entry/star", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: entryKey, star: !starred }) });
  const j = await resp.json();
  if (!resp.ok) return toast("Star failed: " + j.error, 5000);
  starred = j.star; paintStar(); toast(starred ? "★ Starred " + entryKey : "☆ Unstarred " + entryKey);
}
starBtn.addEventListener("click", toggleStar);

let overlay = null;
function startSnip() {
  if (overlay) return stopSnip();
  overlay = document.createElement("div"); overlay.id = "bg-overlay";
  const box = document.createElement("div"); box.id = "bg-box"; overlay.appendChild(box);
  document.body.appendChild(overlay);
  btn.classList.add("on");
  let x0, y0, dragging = false;
  overlay.addEventListener("mousedown", (e) => { dragging = true; x0 = e.clientX; y0 = e.clientY; Object.assign(box.style, { left: x0 + "px", top: y0 + "px", width: 0, height: 0, display: "block" }); });
  overlay.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    Object.assign(box.style, { left: Math.min(x0, e.clientX) + "px", top: Math.min(y0, e.clientY) + "px", width: Math.abs(e.clientX - x0) + "px", height: Math.abs(e.clientY - y0) + "px" });
  });
  overlay.addEventListener("mouseup", async (e) => {
    dragging = false;
    const sel = { left: Math.min(x0, e.clientX), top: Math.min(y0, e.clientY), right: Math.max(x0, e.clientX), bottom: Math.max(y0, e.clientY) };
    stopSnip();
    if (sel.right - sel.left < 8 || sel.bottom - sel.top < 8) return;
    try { await capture(sel); } catch (err) { toast("Snip failed: " + err.message, 6000); console.error(err); }
  });
}
function stopSnip() { overlay?.remove(); overlay = null; btn.classList.remove("on"); }

function pageAt(sel) {
  const cx = (sel.left + sel.right) / 2, cy = (sel.top + sel.bottom) / 2;
  let best = null, bestArea = 0;
  for (const el of document.querySelectorAll("#viewer .page")) {
    const r = el.getBoundingClientRect();
    const w = Math.min(r.right, sel.right) - Math.max(r.left, sel.left);
    const h = Math.min(r.bottom, sel.bottom) - Math.max(r.top, sel.top);
    const area = w > 0 && h > 0 ? w * h : 0;
    if (area > bestArea || (!best && cx >= r.left && cx <= r.right && cy >= r.top && cy <= r.bottom)) { best = el; bestArea = area; }
  }
  return best;
}

async function capture(sel) {
  const pageEl = pageAt(sel);
  if (!pageEl) throw new Error("select inside a page");
  const n = +pageEl.dataset.pageNumber;
  const r = pageEl.getBoundingClientRect();
  const fx0 = Math.max(0, (sel.left - r.left) / r.width), fy0 = Math.max(0, (sel.top - r.top) / r.height);
  const fx1 = Math.min(1, (sel.right - r.left) / r.width), fy1 = Math.min(1, (sel.bottom - r.top) / r.height);
  const page = await app.pdfDocument.getPage(n);
  const viewport = page.getViewport({ scale: DPI / 72, rotation: (page.rotate + (app.pdfViewer.pagesRotation || 0)) % 360 });
  const x = Math.round(fx0 * viewport.width), y = Math.round(fy0 * viewport.height);
  const w = Math.round((fx1 - fx0) * viewport.width), h = Math.round((fy1 - fy0) * viewport.height);
  const canvas = document.createElement("canvas"); canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
  await page.render({ canvasContext: ctx, viewport, transform: [1, 0, 0, 1, -x, -y], background: "#fff" }).promise;
  const blob = await new Promise((res) => canvas.toBlob(res, "image/jpeg", 0.92));
  const resp = await fetch(`/api/snapshot?pdf=${encodeURIComponent(REL)}&ext=.jpg`, { method: "POST", body: blob });
  const j = await resp.json();
  if (!resp.ok) throw new Error(j.error);
  toast(`Saved <b>${j.file}</b> (page ${n}, ${w}×${h})`);
}

btn.addEventListener("click", startSnip);
window.addEventListener("keydown", (e) => {
  if (e.altKey && e.code === "KeyS") { e.preventDefault(); startSnip(); }
  if (e.altKey && e.code === "KeyD") { e.preventDefault(); toggleStar(); }
  if (e.key === "Escape" && overlay) stopSnip();
}, true);

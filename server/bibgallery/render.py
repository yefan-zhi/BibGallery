"""Gallery HTML. One page works on mac and win.

dynamic (served by the local server): PDFs open in the built-in reader, live refresh,
          edit/attach/delete controls.
static  (exported to _html/): relative file links, works without the server.
"""

from html import escape
from urllib.parse import quote

from . import config
from .util import QuickUtils

CSS_FILE = config.SERVER_DIR / "static" / "gallery.css"
FONTS = [("Libertinus Sans", "LibertinusSans-Regular.otf", "normal", "400"),
         ("Libertinus Sans", "LibertinusSans-Italic.otf", "italic", "400"),
         ("Libertinus Sans", "LibertinusSans-Bold.otf", "normal", "700"),
         ("Libertinus Mono", "LibertinusMono-Regular.otf", "normal", "400")]


def _css(font_base: str):
    faces = "".join(
        # installed fonts are matched by each style's full / PostScript name ("Libertinus Sans Bold",
        # "LibertinusSans-Bold"), not the family name; then the bundled file (cached) as a fallback.
        # font-display:block avoids the flash of a stand-in font while it loads.
        f'@font-face{{font-family:"{fam}";src:local("{fam} {f.split("-")[1][:-4]}"),local("{f[:-4]}"),'
        f'url("{font_base}{f}") format("opentype");'
        f"font-style:{style};font-weight:{weight};font-display:block}}\n"
        for fam, f, style, weight in FONTS)
    return faces + CSS_FILE.read_text(encoding="utf-8")


def _q(path: str) -> str:
    return quote(path, safe="/")


# The one icon set (card toolbar, PDF reader, image editor): 16-unit grid, same 1.3 stroke,
# round caps/joins. The browser gets it as /static/icons.js (window.BG_ICONS).
_SVG = ('<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.3" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{}</svg>')
ICONS = {k: _SVG.format(d) for k, d in {
    "check": '<path d="M3.5 8.5l3 3 6-7"/>',
    "undo": '<path d="M4 6.5h6a3 3 0 0 1 0 6H6.5"/><path d="M6.5 4L4 6.5 6.5 9"/>',
    "pause": '<path d="M6 4v8M10 4v8"/>',
    "play": '<path d="M5.5 3.8v8.4L12 8z"/>',
    "note": '<path d="M4 2.5h5.5L12 5v8.5H4z"/><path d="M9.5 2.5V5H12M6 8h4M6 10.5h4"/>',
    "copy": '<rect x="5.5" y="5.5" width="7.5" height="7.5" rx="1.2"/><path d="M10.5 5.5V4.2A1.2 1.2 0 0 0 9.3 3H4.2A1.2 1.2 0 0 0 3 4.2v5.1a1.2 1.2 0 0 0 1.2 1.2h1.3"/>',
    "edit": '<path d="M10.8 3.2l2 2L6 12l-2.7.7.7-2.7z"/><path d="M9.5 4.5l2 2"/>',
    "plus": '<path d="M8 3.5v9M3.5 8h9"/>',
    "minus": '<path d="M3.5 8h9"/>',
    "scissors": '<circle cx="4.5" cy="11.5" r="2"/><circle cx="11.5" cy="11.5" r="2"/><path d="M6 10.2L12.5 2.5M10 10.2L3.5 2.5"/>',
    "mark": '<path d="M4 12.5l1.5-3.5 5.5-5.5 2 2-5.5 5.5z"/><path d="M3 14.2h5"/>',
    "text": '<path d="M3.5 4.5V3h9v1.5M8 3v10M6 13h4"/>',
    "star": '<path d="M8 2.2l1.75 3.6 3.95.55-2.86 2.78.68 3.92L8 11.2l-3.52 1.85.68-3.92L2.3 6.35l3.95-.55z"/>',
    "starfill": '<path fill="currentColor" d="M8 2.2l1.75 3.6 3.95.55-2.86 2.78.68 3.92L8 11.2l-3.52 1.85.68-3.92L2.3 6.35l3.95-.55z"/>',
    "home": '<path d="M2.5 7.5L8 3l5.5 4.5"/><path d="M4 6.5v6.5h3v-3.5h2v3.5h3V6.5"/>',
    "folder": '<path d="M2.5 4.5a1 1 0 0 1 1-1h3l1.5 1.5h4.5a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1h-9a1 1 0 0 1-1-1z"/>',
    "gallery": '<rect x="2.5" y="2.5" width="4.5" height="4.5" rx="1"/><rect x="9" y="2.5" width="4.5" height="4.5" rx="1"/><rect x="2.5" y="9" width="4.5" height="4.5" rx="1"/><rect x="9" y="9" width="4.5" height="4.5" rx="1"/>',
    "trash": '<path d="M3 4.5h10M6.5 4.5V3.3a.8.8 0 0 1 .8-.8h1.4a.8.8 0 0 1 .8.8v1.2M4.3 4.5l.6 8.2a1 1 0 0 0 1 .8h4.2a1 1 0 0 0 1-.8l.6-8.2"/><path d="M6.8 7v4M9.2 7v4"/>',
}.items()}


def card(v: dict, dynamic: bool, static_prefix="") -> str:
    cat = v["category"]
    if v["pdf"]:
        pdf_href = (f"/view/{_q(cat)}/{_q(v['pdf'])}" if dynamic
                    else f"{static_prefix}{_q(cat)}/{_q(v['pdf'])}")
    else:
        pdf_href = None
    title = escape(QuickUtils.compress_string(v["title"]))
    key = escape(v["key"])
    link = f'<a href="{pdf_href}">{title}</a>' if pdf_href else f'<span class="t">{title}</span>'
    tools = ""
    if dynamic:  # top-left toggle: hollow = not starred, click to star
        star = (f'<button class="star-badge{" on" if v.get("star") else ""}" data-act="star" '
                f'title="{"Unstar" if v.get("star") else "Star"}">{"★" if v.get("star") else "☆"}</button>')
    else:
        star = '<span class="star-badge on" title="Starred">★</span>' if v.get("star") else ""
    tags = (['<span class="tag pending">PENDING</span>'] if v.get("pending") else []) + \
           (['<span class="tag misc">MISC</span>'] if v.get("misc") else
            ['<span class="tag nopdf">NO PDF</span>'] if not v["pdf"] else []) + \
           (['<span class="tag mine">my work</span>'] if v.get("mine") else [])
    mine = f'<div class="card-foot">{"".join(tags)}</div>' if tags else ""
    if dynamic:
        complete_btn = ""
        if v.get("incomplete"):
            complete_btn = f'<button data-act="complete" data-on="1" title="Mark as complete (keeps it white even without PDF/image)">{ICONS["check"]}</button>'
        elif v.get("manual_complete"):
            complete_btn = f'<button data-act="complete" data-on="0" title="Undo manual complete">{ICONS["undo"]}</button>'
        pend = v.get("pending")
        tools = ('<div class="tools">' + complete_btn +
                 f'<button data-act="pending" data-on="{0 if pend else 1}" title="{"Remove from pending" if pend else "Mark as pending"}">{ICONS["play" if pend else "pause"]}</button>'
                 f'<button data-act="note" title="Add a note">{ICONS["note"]}</button>'
                 f'<button data-act="copy" title="Copy BibTeX (Shift-click: LaTeX-encoded)">{ICONS["copy"]}</button>'
                 + (f'<button data-act="reveal" title="Show PDF in folder">{ICONS["folder"]}</button>' if v["pdf"] else '') +
                 f'<button data-act="edit" title="Edit">{ICONS["edit"]}</button>'
                 + ('' if v["pdf"] else f'<button data-act="attach" title="Attach a PDF (or drop files here)">{ICONS["plus"]}</button>') +
                 f'<button data-act="delete" title="Delete entry">{ICONS["trash"]}</button></div>')
    missing = [w for w, ok in (("PDF", v["pdf"]), ("image", v["images"])) if not ok]
    tip = (f' title="Incomplete: missing {" and ".join(missing)}"' if v.get("incomplete")
           else ' title="Marked complete manually"' if v.get("manual_complete") and missing else "")
    venue = (f'<div class="venue" title="{escape(v["venue"])}">{escape(v["venue"])}</div>'
             if v.get("venue") else "")
    box_cls = ("title-box" + (" starred" if v.get("star") else "") + (" incomplete" if v.get("incomplete") else "") + (" misc" if v.get("misc") else "") + (" pending" if v.get("pending") else "")
               + (" has-foot" if tags else ""))
    ent_cls = "entry" + (" is-incomplete" if v.get("incomplete") else "") + (" is-mine" if v.get("mine") else "") + (" is-pending" if v.get("pending") else "")
    hay = " ".join(str(x) for x in (v["key"], v["title"], v.get("author", ""), v.get("year", ""), v.get("doi", ""),
                                     v.get("venue", ""), v["theme"], cat, *(v.get("notes") or [])) if x)
    out = [f'<div class="{ent_cls}" data-key="{key}" data-category="{escape(cat)}" data-q="{escape(hay.lower())}">'
           f'<div class="{box_cls}"{tip}>{star}{tools}<h4><div class="s" title="">{key}</div>{venue}<div class="divider"></div>{link}</h4>{mine}</div>']
    for i, note in enumerate(v.get("notes") or []):
        if dynamic:
            out.append(f'<div class="note" data-i="{i}" title="Click to edit">'
                       f'<div class="note-text">{escape(note)}</div>'
                       f'<button class="note-del" data-i="{i}" title="Delete this note">×</button></div>')
        else:
            out.append(f'<div class="note"><div class="note-text">{escape(note)}</div></div>')
    for img in v["images"]:
        ver = (v.get("image_ver") or {}).get(img)
        src = (f"/files/{_q(cat)}/{_q(img)}" + (f"?v={ver}" if ver else "")) if dynamic else f"{static_prefix}{_q(cat)}/{_q(img)}"
        im = f'<img loading="lazy" src="{src}" data-file="{escape(img)}" draggable="false">'
        im = f'<a href="{pdf_href}">{im}</a>' if pdf_href else im
        dele = (f'<button class="img-edit" data-file="{escape(img)}" title="Mark up this image: pen, highlighter, text">{ICONS["edit"]}</button>'
                f'<button class="img-del" data-file="{escape(img)}" title="Delete this image">×</button>'
                if dynamic else "")
        drag = ' draggable="true"' if dynamic else ""
        out.append(f'<div class="image"{drag}>{im}{dele}</div>')
    out.append("</div>")
    return "\n".join(out)


FILTERS = [("incomplete", "Incomplete"), ("mine", "My work"), ("pending", "Pending")]


def _filters(views):
    """Three Show / Hide / Only switches (state lives in the browser, see FILTER_JS)."""
    rows = []
    for f, label in FILTERS:
        n = sum(bool(v.get(f)) for v in views)
        low = label.lower()
        rows.append(f'<div class="filter f-{f}" data-f="{f}">'
                    f'<span class="seg"><button type="button" data-v="show" title="Show {low}">✓</button>'
                    f'<button type="button" data-v="hide" title="Hide {low}">✕</button>'
                    f'<button type="button" data-v="only" title="Only {low}"><svg viewBox="0 0 14 14" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" aria-hidden="true"><circle cx="7" cy="7" r="4.2"/><path d="M7 .8v3M7 10.2v3M.8 7h3M10.2 7h3"/></svg></button></span>'
                    f'<span class="flabel">{label}</span><span class="count">{n}</span></div>')
    return '<div class="filters">' + "".join(rows) + "</div>"


def _flags(v) -> str:
    """One digit per entry for the browser: 1 incomplete + 2 mine + 4 pending."""
    return str((1 if v.get("incomplete") else 0) | (2 if v.get("mine") else 0) | (4 if v.get("pending") else 0))


def _has(views):
    cls = (["has-incomplete"] if any(v["incomplete"] for v in views) else []) + \
          (["has-mine"] if any(v["mine"] for v in views) else []) + \
          (["all-pending"] if views and all(v["pending"] for v in views) else [])
    return " ".join(cls)


def category_body(store, name, dynamic=True, static_prefix=""):
    cat = store.categories[name]
    groups = {}
    for e in cat.lib.entries:
        v = store.entry_view(cat, e)
        groups.setdefault(v["theme"], []).append(v)
    allv = [v for vs in groups.values() for v in vs]
    content, sidebar = [], [_filters(allv)]
    content.append('<div id="search-head" class="theme-box search-box" hidden><h2><span><span class="n">0</span> matching entries</span></h2></div>')
    starred = [v for theme in sorted(groups) for v in groups[theme] if v["star"]]
    if starred:
        content.append(f'<span id="__starred"></span><div class="theme-box starred-box"><h2><span class="theme-star static">★</span>Starred<span class="tcount">{len(starred)}</span></h2>')
        content += [card(v, dynamic, static_prefix) for v in starred]
        content.append("</div>")
        sidebar.append(f'<p class="starred-link {_has(starred)}"><a href="#__starred" target="_self">'
                       f'<b>★ Starred</b><span class="n">{len(starred)}</span></a></p>')
    star_themes = store.starred_themes(name)
    for theme in sorted(groups, key=lambda t: (t not in star_themes, t)):  # starred themes first
        vs = groups[theme]
        st_on = theme in star_themes
        tbtn = (f'<button class="theme-star" data-theme="{escape(theme)}" data-on="{0 if st_on else 1}" '
                f'title="{"Unstar" if st_on else "Star"} theme">{"★" if st_on else "☆"}</button>') if dynamic else (
                '<span class="theme-star static">★</span>' if st_on else "")
        content.append(f'<span id="{escape(theme)}"></span><div class="theme-box{" theme-starred" if st_on else ""}">'
                       f'<h2>{tbtn}{escape(theme.replace("-", " "))}<span class="tcount">{len(vs)}</span></h2>')
        ordered = sorted(vs, key=lambda v: not v["star"])  # starred first, otherwise bib order
        content += [card(v, dynamic, static_prefix) for v in ordered]
        content.append("</div>")
        cls = (_has(vs) + (" theme-starred-link" if st_on else "")).strip()
        mark = "★ " if st_on else ""
        sidebar.append(f'<p class="{cls}"><a href="#{escape(theme)}" target="_self">{mark}{escape(theme.replace("-", " "))}'
                       f'<span class="n">{len(vs)}</span></a></p>')
    return "\n".join(sidebar), "\n".join(content)


def _nav(store, current, dynamic):
    if not dynamic:
        opts = '<p><a href="index.html" target="_self"><i>All categories</i></a></p>' + "".join(
            f'<p><a href="{_q(c)}.html" target="_self">{escape(c.replace("-", " "))}</a></p>' for c in store.categories)
        return (f'<div class="nav"><a href="index.html" target="_self"><b>BibGallery</b></a><span class="zoom"><button type="button" data-zoom="-1" aria-label="Shorter rows" data-tip="Shorter rows">−</button><button type="button" data-zoom="1" aria-label="Taller rows" data-tip="Taller rows">+</button></span></div>'
                f'<details><summary>{escape(current.replace("-", " ") or "Categories")}</summary>{opts}</details><hr>')
    opts = "".join(f'<option value="{escape(c)}"{" selected" if c == current else ""}>{escape(c.replace("-", " "))}</option>'
                   for c in store.categories)
    # "All categories" goes to the home page
    opts = f'<option value=""{" selected" if not current else ""}>All categories</option>' + opts
    return ('<div class="nav"><span id="live" title="Live updates"></span><a href="/" target="_self"><b>BibGallery</b></a>'
            '<span class="zoom"><button type="button" data-zoom="-1" aria-label="Shorter rows" data-tip="Shorter rows">−</button><button type="button" data-zoom="1" aria-label="Taller rows" data-tip="Taller rows">+</button></span></div>'
            f'<select id="catsel">{opts}</select>'
            f'<form action="/search" target="_self" class="qform"><input name="q" placeholder="{"Search this category…" if current else "Search all…"}" autocomplete="off">'
            '<button type="button" class="qclear" title="Clear search (Esc)" aria-label="Clear search" hidden>×</button></form>'
            '<button id="newentry" class="wide" title="Add an entry from a PDF, DOI, arXiv ID or BibTeX">＋ New entry</button><hr>')


FILTER_JS = """<script>
// Sidebar filters (static and live pages): Show / Hide / Only for incomplete, my work, pending.
// Remembered per browser. Everything shown -- cards, theme boxes, sidebar themes and their counts,
// home-page tiles -- follows the result.
(function () {
  var DEF = { incomplete: "show", mine: "show", pending: "hide" };
  var BIT = { incomplete: 1, mine: 2, pending: 4 };
  var CLS = { incomplete: "is-incomplete", mine: "is-mine", pending: "is-pending" };
  var override = null;  // temporary "show everything" (jump to an entry), not saved
  var terms = [];       // live search on a category page: every word must appear in the card's data-q
  window.bgSetSearch = function (q) {
    terms = (q || "").toLowerCase().split(/\s+/).filter(Boolean);
    window.bgSyncFilter();
  };
  function matches(e) {
    if (!terms.length) return true;
    var hay = e.dataset.q || "";
    for (var i = 0; i < terms.length; i++) if (hay.indexOf(terms[i]) < 0) return false;
    return true;
  }
  function state() {
    if (override) return override;
    var s = {};
    for (var f in DEF) {
      var v = null;
      try { v = localStorage.getItem("bg-filter-" + f); } catch (e) {}
      s[f] = (v === "show" || v === "hide" || v === "only") ? v : DEF[f];
    }
    return s;
  }
  function pass(s, has) {  // has(f) -> bool
    for (var f in s) {
      if (s[f] === "hide" && has(f)) return false;
      if (s[f] === "only" && !has(f)) return false;
    }
    return true;
  }
  function setCount(el, n) { if (el) el.textContent = n; }
  window.bgSyncFilter = function () {
    var s = state();
    document.querySelectorAll(".filter[data-f]").forEach(function (row) {
      row.querySelectorAll("button[data-v]").forEach(function (b) { b.classList.toggle("on", b.dataset.v === s[row.dataset.f]); });
    });
    // cards
    document.querySelectorAll(".entry").forEach(function (e) {
      e.classList.toggle("f-out", !matches(e) || !pass(s, function (f) { return e.classList.contains(CLS[f]); }));
    });
    // theme boxes (only those that hold entries) and their counts
    var total = 0;
    document.querySelectorAll(".theme-box").forEach(function (box) {
      var all = box.querySelectorAll(".entry");
      if (!all.length) return;
      var n = box.querySelectorAll(".entry:not(.f-out)").length;
      if (!box.classList.contains("starred-box")) total += n;
      box.classList.toggle("f-out", n === 0);
      setCount(box.querySelector("h2 .tcount"), n);
    });
    document.querySelectorAll(".vis-total").forEach(function (el) { el.textContent = total; });
    var sh = document.getElementById("search-head");
    if (sh) { sh.hidden = !terms.length; sh.querySelector(".n").textContent = total; }
    // sidebar theme links
    document.querySelectorAll("#themes p a[href^='#']").forEach(function (a) {
      var anchor = document.getElementById(decodeURIComponent(a.getAttribute("href").slice(1)));
      var box = anchor && anchor.nextElementSibling;
      if (!box || !box.classList.contains("theme-box")) return;
      var n = box.querySelectorAll(".entry:not(.f-out)").length;
      a.parentNode.classList.toggle("f-out", n === 0);
      setCount(a.querySelector(".n"), n);
    });
    // home-page tiles: count from per-entry flag digits
    var tiles = document.querySelectorAll(".cat-tile[data-flags]"), counts = [], most = 1;
    tiles.forEach(function (t, i) {
      var n = 0, d = t.dataset.flags;
      for (var k = 0; k < d.length; k++) {
        var x = +d[k];
        if (pass(s, function (f) { return (x & BIT[f]) !== 0; })) n++;
      }
      counts[i] = n; if (n > most) most = n;
    });
    tiles.forEach(function (t, i) {
      var n = counts[i];
      t.classList.toggle("f-out", n === 0);
      setCount(t.querySelector(".cnt"), n + (n === 1 ? " entry" : " entries"));
      var bar = t.querySelector(".bar i"); if (bar) bar.style.width = (100 * n / most).toFixed(1) + "%";
    });
    if (window.bgFitCards) window.bgFitCards();
  };
  window.bgFilterShowAll = function () { override = { incomplete: "show", mine: "show", pending: "show" }; window.bgSyncFilter(); };
  document.addEventListener("click", function (e) {
    var b = e.target.closest && e.target.closest(".filter[data-f] button[data-v]");
    if (!b) return;
    override = null;
    try { localStorage.setItem("bg-filter-" + b.closest(".filter").dataset.f, b.dataset.v); } catch (err) {}
    window.bgSyncFilter();
  });
  document.addEventListener("DOMContentLoaded", window.bgSyncFilter);
})();
// Quick tooltips for every button / control with a title (the browser's own appear late).
(function () {
  var tip = null, cur = null, timer = 0;
  function target(el) { return el && el.closest ? el.closest("button[title],button[data-tip],[data-tip]") : null; }  // buttons only
  function hide() { clearTimeout(timer); cur = null; if (tip) tip.style.opacity = "0"; }
  function show(el) {
    var text = el.dataset.tip;
    if (!text) return;
    if (!tip) { tip = document.createElement("div"); tip.className = "bg-tip"; document.body.appendChild(tip); }
    tip.textContent = text; tip.style.opacity = "0"; tip.style.display = "block";
    var r = el.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    var x = Math.min(Math.max(6, r.left + r.width / 2 - w / 2), innerWidth - w - 6);
    var y = r.top - h - 7; if (y < 6) y = r.bottom + 7;
    tip.style.left = x + "px"; tip.style.top = y + "px"; tip.style.opacity = "1";
  }
  document.addEventListener("pointerover", function (e) {
    var el = target(e.target);
    if (el === cur) return;
    hide();
    if (!el) return;
    if (el.hasAttribute("title")) { if (!el.dataset.tip) el.dataset.tip = el.getAttribute("title"); el.removeAttribute("title"); }
    if (el.disabled) return;
    cur = el; timer = setTimeout(function () { if (cur === el) show(el); }, 250);
  });
  document.addEventListener("pointerdown", hide, true);
  document.addEventListener("scroll", hide, true);
  window.addEventListener("blur", hide);
})();
// Click a card's citation key to copy it (live and static pages).
document.addEventListener("click", function (e) {
  var k = e.target.closest && e.target.closest(".title-box h4 .s");
  if (!k) return;
  e.preventDefault(); e.stopPropagation();
  var key = k.textContent.trim();
  function done() {
    k.classList.remove("copied"); void k.offsetWidth; k.classList.add("copied");
    setTimeout(function () { k.classList.remove("copied"); }, 1200);
    if (typeof window.toast === "function") window.toast("Copied " + key);
  }
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(key).then(done, fallback); else fallback();
  function fallback() {
    var t = document.createElement("textarea"); t.value = key; document.body.appendChild(t); t.select();
    try { document.execCommand("copy"); } catch (err) {} t.remove(); done();
  }
});
// Sidebar right padding = 16px minus the real scrollbar width (0 with overlay scrollbars).
document.addEventListener("DOMContentLoaded", function () {
  var s = document.querySelector(".sidebar"); if (!s) return;
  var cs = getComputedStyle(s);
  var sb = s.offsetWidth - s.clientWidth - parseFloat(cs.borderLeftWidth) - parseFloat(cs.borderRightWidth);
  document.documentElement.style.setProperty("--sb-pr", Math.max(0, 16 - sb) + "px");
});
// Cards whose key + venue + title are taller than the card: drop title lines until it all fits.
window.bgFitCards = function () {
  var boxes = Array.prototype.slice.call(document.querySelectorAll(".title-box"));
  var titles = boxes.map(function (b) { var t = b.querySelector("h4 a, h4 .t"); if (t) t.style.removeProperty("-webkit-line-clamp"); return t; });
  function over(b) {
    // The title is centred by equal spacers above and below it (inside the padding; the one below
    // ends at the tags). Too much text squeezes the spacer below first, so the text ends up
    // touching the bottom: shorten the title until the space below is at least the space above.
    var cs = getComputedStyle(b), r = b.getBoundingClientRect(), h = b.querySelector("h4").getBoundingClientRect();
    var f = b.querySelector(".card-foot"), fr = f && f.offsetParent ? f.getBoundingClientRect() : null;
    var innerTop = r.top + parseFloat(cs.borderTopWidth) + parseFloat(cs.paddingTop);
    var innerBottom = fr ? fr.top : r.bottom - parseFloat(cs.borderBottomWidth) - parseFloat(cs.paddingBottom);
    return (innerBottom - h.bottom) < (h.top - innerTop) - 1;
  }
  boxes.forEach(function (b, i) {
    var t = titles[i];
    if (!t || !b.clientHeight || !over(b)) return;
    var n = parseInt(getComputedStyle(t).webkitLineClamp, 10) || 4;
    while (n > 1 && over(b)) { n--; t.style.setProperty("-webkit-line-clamp", String(n), "important"); }
  });
};
document.addEventListener("DOMContentLoaded", function () {
  window.bgFitCards();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(window.bgFitCards);
});
// Row-height zoom: 50% = 200px rows (the original size), 10%..100% in 10% steps; font size unchanged.
(function () {
  var Z = 50;
  try { Z = parseInt(localStorage.getItem("bg-rowzoom"), 10) || 50; } catch (e) {}
  try { localStorage.removeItem("bg-zoom"); } catch (e) {}  // value saved while the click bug was active
  function apply() {
    Z = Math.max(10, Math.min(100, Z));
    document.documentElement.style.setProperty("--img-h", (Z * 4) + "px");
    document.documentElement.dataset.rowzoom = Z;
    document.querySelectorAll("button[data-zoom]").forEach(function (b) {
      b.dataset.tip = (b.dataset.zoom === "1" ? "Taller rows" : "Shorter rows") + " (now " + Z + "%; text size stays the same)";
    });
    document.querySelectorAll("button[data-zoom]").forEach(function (b) {
      b.disabled = (b.dataset.zoom === "1" && Z >= 100) || (b.dataset.zoom === "-1" && Z <= 10);
    });
  }
  window.bgSyncZoom = apply;
  apply();
  document.addEventListener("click", function (e) {
    var b = e.target.closest && e.target.closest("button[data-zoom]");
    if (!b) return;
    Z += 10 * parseInt(b.dataset.zoom, 10); apply(); window.bgFitCards();
    try { localStorage.setItem("bg-rowzoom", String(Z)); } catch (err) {}
  });
  document.addEventListener("DOMContentLoaded", apply);
})();
</script>"""


def page(title, sidebar, content, dynamic, category=""):
    script = ('<link rel="stylesheet" href="/static/imgedit.css"><script src="/static/icons.js" defer></script><script src="/static/imgedit.js" defer></script>'
              '<script src="/static/gallery.js" defer></script>' if dynamic else "") + FILTER_JS
    font_base = "/static/fonts/" if dynamic else "../server/static/fonts/"
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<base target="_blank">
<style>{_css(font_base)}</style>
{script}
</head>
<body data-category="{escape(category)}">
<div class="layout">
<nav class="sidebar">{sidebar}</nav>
<main class="content">{content}</main>
</div>
</body>
</html>"""


def category_page(store, name, dynamic=False, static_prefix=""):
    sb, content = category_body(store, name, dynamic, static_prefix)
    return page(name, _nav(store, name, dynamic) + '<div id="themes">' + sb + "</div>", content, dynamic, name)


def index_page(store, static=False):
    dynamic = not static
    rows = []
    cats = store.categories_summary()
    most = max([c["entries"] for c in cats] + [1])
    views = {name: [store.entry_view(cat, e) for e in cat.lib.entries] for name, cat in store.categories.items()}
    for c in cats:
        href = f"{_q(c['name'])}.html" if static else f"/c/{_q(c['name'])}"
        n = c["entries"]
        pct = 100 * n / most
        flags = "".join(_flags(v) for v in views.get(c["name"], []))
        rows.append(f'<a class="cat-tile" href="{href}" target="_self" data-flags="{flags}"><b>{escape(c["name"].replace("-", " "))}</b>'
                    f'<span class="cnt">{n} {"entry" if n == 1 else "entries"}</span>'
                    f'<i class="bar" title="Entries shown, relative to the largest category"><i style="width:{pct:.1f}%"></i></i></a>')
    content = '<div class="theme-box"><h2>Categories</h2>' + "".join(rows) + "</div>"
    allv = [v for vs in views.values() for v in vs]
    return page("BibGallery", _nav(store, "", dynamic) + '<div id="themes">' + _filters(allv) + "</div>", content, dynamic)


def search_content(store, q):
    """Search results grouped by category (an empty box lists every entry).
    Returns (results, content html, sidebar html: filters + one link per category with its count)."""
    if not q.strip():
        results = []
        for name, cat in sorted(store.categories.items()):
            vs = [store.entry_view(cat, e) for e in cat.lib.entries]
            vs.sort(key=lambda v: (not v["star"], v["theme"], v["key"]))
            results += vs
        head = f'All <span class="vis-total">{len(results)}</span> entries'
    else:
        results = store.search(q, limit=1000)
        head = f'<span class="vis-total">{len(results)}</span> result{"" if len(results) == 1 else "s"} for “{escape(q)}”'
    groups = {}
    for v in results:
        groups.setdefault(v["category"], []).append(v)
    parts, links = [f'<div class="theme-box search-box"><h2><span>{head}</span></h2></div>'], []
    for name in sorted(groups):
        vs, anchor = groups[name], "cat-" + name
        label = escape(name.replace("-", " "))
        parts.append(f'<span id="{escape(anchor)}"></span><div class="theme-box"><h2>{label}<span class="tcount">{len(vs)}</span></h2>'
                     + "\n".join(card(v, True) for v in vs) + "</div>")
        links.append(f'<p><a href="#{escape(anchor)}" target="_self">{label}<span class="n">{len(vs)}</span></a></p>')
    if not groups:
        parts.append('<p class="muted">No matches.</p>')
    return results, "".join(parts), _filters(results) + "".join(links)


def search_page(store, q):
    results, content, sidebar = search_content(store, q)
    return page(f"Search: {q}", _nav(store, "", True) + '<div id="themes">' + sidebar + "</div>",
                content, True)


def icons_js() -> str:
    """window.BG_ICONS for the reader (snip.js) and the image editor (imgedit.js)."""
    import json
    return "window.BG_ICONS = " + json.dumps(ICONS, ensure_ascii=False) + ";\n"

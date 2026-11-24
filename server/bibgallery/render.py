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
        f'@font-face{{font-family:"{fam}";src:local("{fam}"),url("{font_base}{f}") format("opentype");'
        f"font-style:{style};font-weight:{weight};font-display:swap}}\n"
        for fam, f, style, weight in FONTS)
    return faces + CSS_FILE.read_text(encoding="utf-8")


def _q(path: str) -> str:
    return quote(path, safe="/")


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
            complete_btn = '<button data-act="complete" data-on="1" title="Mark as complete (keeps it white even without PDF/image)">✓</button>'
        elif v.get("manual_complete"):
            complete_btn = '<button data-act="complete" data-on="0" title="Undo manual complete">↺</button>'
        tools = ('<div class="tools">' + complete_btn +
                 f'<button data-act="pending" data-on="{0 if v.get("pending") else 1}" title="{"Remove from pending" if v.get("pending") else "Mark as pending (hidden unless Show pending is on)"}">{"▶" if v.get("pending") else "⏸"}</button>'
                 '<button data-act="copy" title="Copy BibTeX (Shift-click: LaTeX-encoded)">⧉</button>'
                 '<button data-act="edit" title="Edit"><span class="flip">✎</span></button>'
                 + ('' if v["pdf"] else '<button data-act="attach" title="Attach a PDF (or drop files here)">＋</button>') +
                 '<button data-act="delete" title="Delete entry">🗑</button></div>')
    missing = [w for w, ok in (("PDF", v["pdf"]), ("image", v["images"])) if not ok]
    tip = (f' title="Incomplete: missing {" and ".join(missing)}"' if v.get("incomplete")
           else ' title="Marked complete manually"' if v.get("manual_complete") and missing else "")
    venue = (f'<div class="venue" title="{escape(v["venue"])}">{escape(v["venue"])}</div>'
             if v.get("venue") else "")
    box_cls = ("title-box" + (" starred" if v.get("star") else "") + (" incomplete" if v.get("incomplete") else "") + (" misc" if v.get("misc") else "") + (" pending" if v.get("pending") else "")
               + (" has-foot" if tags else ""))
    ent_cls = "entry" + (" is-incomplete" if v.get("incomplete") else "") + (" is-mine" if v.get("mine") else "") + (" is-pending" if v.get("pending") else "")
    out = [f'<div class="{ent_cls}" data-key="{key}" data-category="{escape(cat)}">'
           f'<div class="{box_cls}"{tip}>{star}{tools}<h4><div class="s">{key}</div>{venue}<div class="divider"></div>{link}</h4>{mine}</div>']
    for img in v["images"]:
        src = f"/files/{_q(cat)}/{_q(img)}" if dynamic else f"{static_prefix}{_q(cat)}/{_q(img)}"
        im = f'<img loading="lazy" src="{src}" data-file="{escape(img)}" draggable="false">'
        im = f'<a href="{pdf_href}">{im}</a>' if pdf_href else im
        dele = (f'<button class="img-del" data-file="{escape(img)}" title="Delete this image">×</button>'
                if dynamic else "")
        drag = ' draggable="true" title="Drag to reorder"' if dynamic else ""
        out.append(f'<div class="image"{drag}>{im}{dele}</div>')
    out.append("</div>")
    return "\n".join(out)


def _filters(views):
    n_inc = sum(v["incomplete"] for v in views)
    n_mine = sum(v["mine"] for v in views)
    n_pend = sum(v["pending"] for v in views)
    return ('<div class="filters">'
            f'<label class="filter f-incomplete"><input type="checkbox" id="only-incomplete"> Only incomplete <span class="count">{n_inc}</span></label>'
            f'<label class="filter f-mine"><input type="checkbox" id="only-mine"> Only my work <span class="count">{n_mine}</span></label>'
            f'<label class="filter f-pending"><input type="checkbox" id="show-pending"> Show pending <span class="count">{n_pend}</span></label>'
            '</div>')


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
        opts = "".join(f'<p><a href="{_q(c)}.html" target="_self">{escape(c.replace("-", " "))}</a></p>'
                       for c in store.categories)
        return (f'<div class="nav"><a href="index.html" target="_self"><b>BibGallery</b></a><span class="zoom" title="Row height (text size stays the same)"><button type="button" data-zoom="-1" aria-label="Lower rows">−</button><button type="button" data-zoom="1" aria-label="Taller rows">+</button></span></div>'
                f'<details><summary>{escape(current.replace("-", " ") or "Categories")}</summary>{opts}</details><hr>')
    opts = "".join(f'<option value="{escape(c)}"{" selected" if c == current else ""}>{escape(c.replace("-", " "))}</option>'
                   for c in store.categories)
    if not current:
        opts = '<option value="" selected>Choose a category…</option>' + opts
    return ('<div class="nav"><span id="live" title="Live updates"></span><a href="/" target="_self"><b>BibGallery</b></a>'
            '<span class="zoom" title="Row height (text size stays the same)"><button type="button" data-zoom="-1" aria-label="Lower rows">−</button><button type="button" data-zoom="1" aria-label="Taller rows">+</button></span></div>'
            f'<select id="catsel">{opts}</select>'
            '<form action="/search" target="_self"><input name="q" placeholder="Search all…" autocomplete="off"></form>'
            '<button id="newentry" class="wide">＋ New entry</button><hr>')


FILTER_JS = """<script>
// Sidebar switches (static and live pages); each is remembered per browser.
(function () {
  var F = { "only-incomplete": "bg-only-incomplete", "only-mine": "bg-only-mine", "show-pending": "bg-show-pending" };
  function get(k) { try { return localStorage.getItem(k) === "1"; } catch (e) { return false; } }
  window.bgSyncFilter = function () {
    for (var id in F) {
      var on = get(F[id]);
      document.body.classList.toggle(id, on);
      var cb = document.getElementById(id);
      if (cb) cb.checked = on;
    }
    if (window.bgFitCards) window.bgFitCards();
  };
  document.addEventListener("change", function (e) {
    if (!(e.target.id in F)) return;
    try { localStorage.setItem(F[e.target.id], e.target.checked ? "1" : "0"); } catch (err) {}
    window.bgSyncFilter();
  });
  document.addEventListener("DOMContentLoaded", window.bgSyncFilter);
})();
// Cards whose key + venue + title are taller than the card: drop title lines until it all fits.
window.bgFitCards = function () {
  var boxes = Array.prototype.slice.call(document.querySelectorAll(".title-box"));
  var titles = boxes.map(function (b) { var t = b.querySelector("h4 a, h4 .t"); if (t) t.style.removeProperty("-webkit-line-clamp"); return t; });
  function over(b) {  // last line of content runs past the card's edge (bottom padding may be used)
    var f = b.querySelector(".card-foot"), h = b.querySelector("h4");
    var last = f && f.offsetParent ? f : h;
    return last.getBoundingClientRect().bottom > b.getBoundingClientRect().bottom - 3;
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
    var t = document.querySelector(".nav .zoom"); if (t) t.title = "Row height " + Z + "% (text size stays the same)";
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
    script = ('<script src="/static/gallery.js" defer></script>' if dynamic else "") + FILTER_JS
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
    for c in cats:
        href = f"{_q(c['name'])}.html" if static else f"/c/{_q(c['name'])}"
        n = c["entries"]
        pct = 100 * n / most
        rows.append(f'<a class="cat-tile" href="{href}" target="_self"><b>{escape(c["name"].replace("-", " "))}</b>'
                    f'<span>{n} {"entry" if n == 1 else "entries"}</span>'
                    f'<i class="bar" title="{n} of {most} (largest category)"><i style="width:{pct:.1f}%"></i></i></a>')
    content = '<div class="theme-box"><h2>Categories</h2>' + "".join(rows) + "</div>"
    return page("BibGallery", _nav(store, "", dynamic), content, dynamic)


def search_content(store, q):
    if not q.strip():  # empty box: every entry, grouped by category
        parts, results = [], []
        for name, cat in sorted(store.categories.items()):
            vs = [store.entry_view(cat, e) for e in cat.lib.entries]
            vs.sort(key=lambda v: (not v["star"], v["theme"], v["key"]))
            results += vs
            parts.append(f'<div class="theme-box"><h2>{escape(name.replace("-", " "))}<span class="tcount">{len(vs)}</span></h2>'
                         + "\n".join(card(v, True) for v in vs) + "</div>")
        return results, (f'<div class="theme-box search-box"><h2>All {len(results)} entries</h2></div>' + "".join(parts))
    results = store.search(q, limit=1000)
    head = f'{len(results)} result{"" if len(results) == 1 else "s"} for “{escape(q)}”'
    return results, (f'<div class="theme-box search-box"><h2>{head}</h2>'
                     + "\n".join(card(v, True) for v in results) + "</div>")


def search_page(store, q):
    results, content = search_content(store, q)
    return page(f"Search: {q}", _nav(store, "", True) + '<div id="themes">' + _filters(results) + "</div>",
                content, True)

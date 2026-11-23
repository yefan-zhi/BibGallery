"""Gallery HTML. Same look as the old head.html; one page works on mac and win.

dynamic (served by the local server): PDFs open in the built-in reader, live refresh,
          edit/attach/delete controls.
static  (exported to _html/): relative file links, works without the server.
"""

from html import escape
from urllib.parse import quote

from . import config
from .util import QuickUtils

CSS_FILE = config.SERVER_DIR / "static" / "gallery.css"


def _css():
    return CSS_FILE.read_text(encoding="utf-8")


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
    link = f'<a href="{pdf_href}">{title}</a>' if pdf_href else title
    tools = ""
    star = '<span class="star-badge" title="Starred">★</span>' if v.get("star") else ""
    if dynamic:
        complete_btn = ""
        if v.get("incomplete"):
            complete_btn = '<button data-act="complete" data-on="1" title="Mark as complete (keeps it white even without PDF/image)">✓</button>'
        elif v.get("manual_complete"):
            complete_btn = '<button data-act="complete" data-on="0" title="Undo manual complete">↺</button>'
        tools = ('<div class="tools">' + complete_btn +
                 f'<button data-act="star" title="{"Unstar" if v.get("star") else "Star"}">{"★" if v.get("star") else "☆"}</button>'
                 '<button data-act="edit" title="Edit">✎</button>'
                 '<button data-act="attach" title="Attach files (or drop them here)">＋</button>'
                 '<button data-act="delete" title="Delete">🗑</button></div>')
    missing = [w for w, ok in (("PDF", v["pdf"]), ("image", v["images"])) if not ok]
    tip = (f' title="Incomplete: missing {" and ".join(missing)}"' if v.get("incomplete")
           else ' title="Marked complete manually"' if v.get("manual_complete") and missing else "")
    box_cls = "title-box" + (" starred" if v.get("star") else "") + (" incomplete" if v.get("incomplete") else "")
    out = [f'<div class="entry{" is-incomplete" if v.get("incomplete") else ""}" data-key="{key}" data-category="{escape(cat)}">'
           f'<div class="{box_cls}"{tip}>{star}{tools}<h4><div class="s">{key}</div><div class="divider"></div>{link}</h4></div>']
    for img in v["images"]:
        src = f"/files/{_q(cat)}/{_q(img)}" if dynamic else f"{static_prefix}{_q(cat)}/{_q(img)}"
        inner = f'<div class="image"><img loading="lazy" src="{src}" data-file="{escape(img)}"></div>'
        out.append(f'<a href="{pdf_href}">{inner}</a>' if pdf_href else inner)
    out.append("</div>")
    return "\n".join(out)


def category_body(store, name, dynamic=True, static_prefix=""):
    cat = store.categories[name]
    groups = {}
    for e in cat.lib.entries:
        v = store.entry_view(cat, e)
        groups.setdefault(v["theme"], []).append(v)
    n_inc = sum(v["incomplete"] for vs in groups.values() for v in vs)
    content, sidebar = [], [f'<label class="filter"><input type="checkbox" id="only-incomplete"> Only incomplete <span class="count">{n_inc}</span></label>']
    starred = [v for theme in sorted(groups) for v in groups[theme] if v["star"]]
    if starred:
        content.append('<span id="__starred"></span><div class="theme-box starred-box"><h2>★ Starred</h2>')
        content += [card(v, dynamic, static_prefix) for v in starred]
        content.append("</div>")
        has = " has-incomplete" if any(v["incomplete"] for v in starred) else ""
        sidebar.append(f'<p class="starred-link{has}"><a href="#__starred" target="_self"><b>★ Starred</b></a></p>')
    star_themes = store.starred_themes(name)
    for theme in sorted(groups, key=lambda t: (t not in star_themes, t)):  # starred themes first
        st_on = theme in star_themes
        tbtn = (f'<button class="theme-star" data-theme="{escape(theme)}" data-on="{0 if st_on else 1}" '
                f'title="{"Unstar" if st_on else "Star"} theme">{"★" if st_on else "☆"}</button>') if dynamic else (
                "★ " if st_on else "")
        content.append(f'<span id="{escape(theme)}"></span><div class="theme-box{" theme-starred" if st_on else ""}">'
                       f'<h2>{tbtn}{escape(theme)}</h2>')
        ordered = sorted(groups[theme], key=lambda v: not v["star"])  # starred first, otherwise bib order
        content += [card(v, dynamic, static_prefix) for v in ordered]
        content.append("</div>")
        has = ' class="has-incomplete"' if any(v["incomplete"] for v in groups[theme]) else ""
        mark = "★ " if st_on else ""
        sidebar.append(f'<p{has}><a href="#{escape(theme)}" target="_self">{mark}{escape(theme.replace("-", " "))}</a></p>')
    return "\n".join(sidebar), "\n".join(content)


def _nav(store, current, dynamic):
    if not dynamic:
        opts = "".join(f'<p><a href="{_q(c)}.html" target="_self">{escape(c.replace("-", " "))}</a></p>'
                       for c in store.categories)
        return f'<div class="nav"><a href="index.html" target="_self"><b>All categories</b></a></div><details><summary>Switch</summary>{opts}</details><hr>'
    opts = "".join(f'<option value="{escape(c)}"{" selected" if c == current else ""}>{escape(c)}</option>'
                   for c in store.categories)
    return ('<div class="nav"><a href="/" target="_self"><b>BibGallery</b></a>'
            '<span id="live" title="live updates">●</span></div>'
            f'<select id="catsel">{opts}</select>'
            '<form action="/search" target="_self"><input name="q" placeholder="Search all…"></form>'
            '<button id="newentry" class="wide">＋ New entry (DOI / arXiv / BibTeX)</button><hr>')


FILTER_JS = """<script>
// "Only incomplete" switch (static and live pages); remembered per browser.
(function () {
  var K = "bg-only-incomplete";
  function get() { try { return localStorage.getItem(K) === "1"; } catch (e) { return false; } }
  window.bgSyncFilter = function () {
    var on = get();
    document.body.classList.toggle("only-incomplete", on);
    var cb = document.getElementById("only-incomplete");
    if (cb) cb.checked = on;
  };
  document.addEventListener("change", function (e) {
    if (e.target.id !== "only-incomplete") return;
    try { localStorage.setItem(K, e.target.checked ? "1" : "0"); } catch (err) {}
    window.bgSyncFilter();
  });
  document.addEventListener("DOMContentLoaded", window.bgSyncFilter);
})();
</script>"""


def page(title, sidebar, content, dynamic, category=""):
    script = ('<script src="/static/gallery.js" defer></script>' if dynamic else "") + FILTER_JS
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{escape(title)}</title>
<base target="_blank">
<style>{_css()}</style>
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
    for c in store.categories_summary():
        href = f"{_q(c['name'])}.html" if static else f"/c/{_q(c['name'])}"
        rows.append(f'<a class="cat-tile" href="{href}" target="_self"><b>{escape(c["name"].replace("-", " "))}</b>'
                    f'<span>{c["entries"]} entries</span></a>')
    content = '<div class="theme-box"><h2>Categories</h2>' + "".join(rows) + "</div>"
    return page("BibGallery", _nav(store, "", dynamic), content, dynamic)


def search_page(store, q):
    results = store.search(q) if q.strip() else []
    content = (f'<div class="theme-box"><h2>{len(results)} results for “{escape(q)}”</h2>'
               + "\n".join(card(v, True) for v in results) + "</div>")
    return page(f"Search: {q}", _nav(store, "", True), content, True)

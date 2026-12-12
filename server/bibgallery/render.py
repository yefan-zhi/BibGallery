"""Gallery HTML. One page works on mac and win.

dynamic (served by the local server): PDFs open in the built-in reader, live refresh,
          edit/attach/delete controls.
static  (exported to _html/): relative file links, works without the server.
"""

from html import escape
from urllib.parse import quote

from . import config
from .util import BibUtils, QuickUtils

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
    "list": '<path d="M6 3.5h8M6 8h8M6 12.5h8"/><circle cx="2.6" cy="3.5" r=".9" fill="currentColor"/><circle cx="2.6" cy="8" r=".9" fill="currentColor"/><circle cx="2.6" cy="12.5" r=".9" fill="currentColor"/>',  # = static/list-icon.svg (the tab icon in list view)
    "reset": '<path d="M3.2 8.5a4.8 4.8 0 1 0 1.4-3.9"/><path d="M3.5 2.3v2.9h2.9"/>',
    "open": '<path d="M4 1.8h5.6L12.5 4.7v9.5H4z"/><path d="M9.6 1.8v2.9h2.9"/>'
            '<text x="8.2" y="11.6" text-anchor="middle" font-size="4.4" font-weight="800" letter-spacing="-.15" '
            'font-family="-apple-system,Segoe UI,Arial,sans-serif" fill="currentColor" stroke="none">PDF</text>',  # open the PDF
    "sidebar": '<rect x="2.5" y="3" width="11" height="10" rx="1.5"/><path d="M6.5 3v10"/>',
    "system": '<rect x="2" y="3" width="12" height="8.5" rx="1.2"/><path d="M6 14h4M8 11.5V14"/>',
    "sun": '<circle cx="8" cy="8" r="2.8"/><path d="M8 1.8v1.4M8 12.8v1.4M1.8 8h1.4M12.8 8h1.4M3.6 3.6l1 1M11.4 11.4l1 1M3.6 12.4l1-1M11.4 4.6l1-1"/>',
    "moon": '<path d="M13 9.6A5.3 5.3 0 1 1 6.4 3a4.3 4.3 0 0 0 6.6 6.6z"/>',
    "pin": '<path d="M6 2.5h4M7 2.5v4L4.5 9h7L9 6.5v-4M8 9v4.5"/>',
    "rect": '<rect x="2.5" y="4" width="11" height="8" rx=".6"/>',
    "ellipse": '<ellipse cx="8" cy="8" rx="5.5" ry="4"/>',
    "star": '<path d="M8 2.2l1.75 3.6 3.95.55-2.86 2.78.68 3.92L8 11.2l-3.52 1.85.68-3.92L2.3 6.35l3.95-.55z"/>',
    "starfill": '<path fill="currentColor" d="M8 2.2l1.75 3.6 3.95.55-2.86 2.78.68 3.92L8 11.2l-3.52 1.85.68-3.92L2.3 6.35l3.95-.55z"/>',
    "home": '<path d="M2.5 7.5L8 3l5.5 4.5"/><path d="M4 6.5v6.5h3v-3.5h2v3.5h3V6.5"/>',
    "folder": '<path d="M2.5 4.5a1 1 0 0 1 1-1h3l1.5 1.5h4.5a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1h-9a1 1 0 0 1-1-1z"/>',
    "gallery": '<rect x="2" y="2" width="6" height="5" rx="1"/><rect x="10" y="2" width="4" height="5" rx="1"/><rect x="2" y="9" width="4" height="5" rx="1"/><rect x="8" y="9" width="6" height="5" rx="1"/>',  # = static/app-icon.svg (patchwork: two rows, blocks of different widths)
    "trash": '<path d="M3 4.5h10M6.5 4.5V3.3a.8.8 0 0 1 .8-.8h1.4a.8.8 0 0 1 .8.8v1.2M4.3 4.5l.6 8.2a1 1 0 0 0 1 .8h4.2a1 1 0 0 0 1-.8l.6-8.2"/><path d="M6.8 7v4M9.2 7v4"/>',
}.items()}


def _complete_btn(v: dict) -> str:
    """Card and list toolbars: mark an incomplete entry complete, or undo that."""
    if v.get("incomplete"):
        return (f'<button data-act="complete" data-on="1" title="Mark as complete (blue like the other entries, not red, '
                f'even without a PDF, screenshot or note)">{ICONS["check"]}</button>')
    if v.get("manual_complete"):
        return f'<button data-act="complete" data-on="0" title="Undo manual complete">{ICONS["undo"]}</button>'
    return ""


def _pages(v: dict):
    """The PDF's page count, from the full-text index (None: no PDF, or not indexed yet)."""
    if not v.get("pdf"):
        return None
    try:
        from . import fulltext
        return fulltext.page_counts().get(v["key"])
    except Exception:
        return None


def _pdf_tag(v: dict, href=None) -> str:
    """The card's PDF label: NO PDF, or the PDF icon and its page count (15p), a link that opens the PDF."""
    if not v["pdf"]:
        return '<span class="tag nopdf">NO PDF</span>'
    n = _pages(v)
    return (f'<a class="tag haspdf" href="{href}" title="Open the PDF{f" ({n} pages)" if n else ""}">{ICONS["open"]}'
            f'{f"<b>{n}p</b>" if n else ""}</a>')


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
    tags = (['<span class="tag pending">PENDING</span>'] if v.get("pending") else []) + [_pdf_tag(v, pdf_href)] + \
           (['<span class="tag mine">my work</span>'] if v.get("mine") else [])
    mine = f'<div class="card-foot">{"".join(tags)}</div>' if tags else ""
    if dynamic:
        complete_btn = _complete_btn(v)
        pend = v.get("pending")
        tools = ('<div class="tools">' + complete_btn +
                 f'<button data-act="pending" data-on="{0 if pend else 1}" title="{"Remove from pending" if pend else "Mark as pending"}">{ICONS["play" if pend else "pause"]}</button>'
                 f'<button data-act="copy" title="Copy BibTeX (Shift-click: LaTeX-encoded)">{ICONS["copy"]}</button>'
                 + (f'<button data-act="reveal" title="Show PDF in folder">{ICONS["folder"]}</button>' if v["pdf"] else '') +
                 f'<button data-act="edit" title="Edit">{ICONS["edit"]}</button>'
                 + ('' if v["pdf"] else f'<button data-act="attach" title="Attach a PDF (or drop files here)">{ICONS["plus"]}</button>') +
                 f'<button data-act="note" title="Add a note">{ICONS["note"]}</button>'
                 f'<button data-act="delete" title="Delete entry">{ICONS["trash"]}</button></div>')
    missing = [w for w, ok in (("PDF", v["pdf"]), ("a screenshot or note", v["images"] or v.get("notes"))) if not ok]
    tip = (f' title="Incomplete: missing {" and ".join(missing)}"' if v.get("incomplete")
           else ' title="Marked complete manually"' if v.get("manual_complete") and missing else "")
    venue = (f'<div class="venue" title="{escape(v["venue"])}">{escape(v["venue"])}</div>'
             if v.get("venue") else "")
    box_cls = ("title-box" + (" starred" if v.get("star") else "") + (" incomplete" if v.get("incomplete") else "") + (" misc" if v.get("misc") else "") + (" pending" if v.get("pending") else "")
               + (" has-foot" if tags else ""))
    ent_cls = "entry" + (" is-incomplete" if v.get("incomplete") else "") + (" is-mine" if v.get("mine") else "") + (" is-pending" if v.get("pending") else "")
    out = [f'<div class="{ent_cls}" data-key="{key}" data-category="{escape(cat)}" data-q="{escape(_hay(v))}">'
           f'<div class="{box_cls}"{tip}>{star}{tools}<h4><div class="s" title="">{key}</div>{venue}<div class="divider"></div>{link}</h4>{mine}</div>']
    notes, images = list(enumerate(v.get("notes") or [])), list(v["images"])
    layout = v.get("layout") or "N" * len(notes) + "I" * len(images)
    open_pdf = (f'<a class="att-pdf" href="{pdf_href}" title="Open the PDF">{ICONS["open"]}</a>' if pdf_href else "")
    for slot in layout:  # notes and images in their one mixed order (new ones at the end)
        if slot == "N":
            i, note = notes.pop(0)
            if dynamic:
                out.append(f'<div class="note" draggable="true" data-i="{i}" title="Click to edit, drag to reorder">'
                           f'<div class="note-text">{escape(note)}</div>{open_pdf}'
                           f'<button class="note-del" data-i="{i}" title="Delete this note">×</button></div>')
            else:
                out.append(f'<div class="note"><div class="note-text">{escape(note)}</div></div>')
            continue
        img = images.pop(0)
        ver = (v.get("image_ver") or {}).get(img)
        src = (f"/files/{_q(cat)}/{_q(img)}" + (f"?v={ver}" if ver else "")) if dynamic else f"{static_prefix}{_q(cat)}/{_q(img)}"
        if dynamic:  # click: mark-up editor; the small buttons open the PDF / delete
            im = f'<img loading="lazy" src="{src}" data-file="{escape(img)}" draggable="false" title="Click to mark up, drag to reorder">'
            dele = open_pdf + f'<button class="img-del" data-file="{escape(img)}" title="Delete this image">×</button>'
        else:  # static page: no editor, the image opens the PDF
            im = f'<img loading="lazy" src="{src}" data-file="{escape(img)}" draggable="false">'
            im = f'<a href="{pdf_href}">{im}</a>' if pdf_href else im
            dele = ""
        drag = ' draggable="true"' if dynamic else ""
        out.append(f'<div class="image"{drag}>{im}{dele}</div>')
    out.append("</div>")
    return "\n".join(out)


def _hay(v) -> str:
    return " ".join(str(x) for x in (v["key"], v["title"], v.get("author", ""), v.get("year", ""), v.get("doi", ""),
                                     v.get("venue", ""), v.get("venue_q", ""), v["theme"], v["category"], *(v.get("notes") or []), v.get("abstract", ""),
                                     v.get("type", ""), "@" + v["type"] if v.get("type") else "") if x).lower()


def list_row(v: dict, dynamic: bool, static_prefix="", with_cat=False) -> str:
    """One entry as a table row (list view): ★, Author-Year-Theme (the key), Venue, Title, Attachments.
    It carries the same .entry classes / data as a card, so filters, search and the card actions work."""
    cat = v["category"]
    pdf_href = ((f"/view/{_q(cat)}/{_q(v['pdf'])}" if dynamic else f"{static_prefix}{_q(cat)}/{_q(v['pdf'])}")
                if v["pdf"] else None)
    cls = ("entry lrow" + (" is-incomplete" if v.get("incomplete") else "") + (" is-mine" if v.get("mine") else "")
           + (" is-pending" if v.get("pending") else "") + (" starred" if v.get("star") else "") + (" misc" if v.get("misc") else ""))
    if dynamic:
        star = (f'<button class="star-badge{" on" if v.get("star") else ""}" data-act="star" '
                f'title="{"Unstar" if v.get("star") else "Star"}">{"★" if v.get("star") else "☆"}</button>')
    else:
        star = '<span class="star-badge on">★</span>' if v.get("star") else ""
    title = escape(v["title"])
    tlink = f'<a href="{pdf_href}">{title}</a>' if pdf_href else f'<span class="t">{title}</span>'
    tags = ("".join(t for t, on in (('<span class="tag pending">PENDING</span>', v.get("pending")),
                                    ('<span class="tag nopdf">NO PDF</span>', not v["pdf"]),  # with a PDF: its tile, under Attachments
                                    ('<span class="tag mine">my work</span>', v.get("mine"))) if on))
    tag_html = f' <span class="card-foot ltags">{tags}</span>' if tags else ""
    # Attachments: the PDF, then notes and images in their one mixed order; a note is a thumbnail-sized card with
    # a note icon (hover shows the text, click edits it)
    notes, images = list(enumerate(v.get("notes") or [])), list(v["images"])
    # the PDF first: a tile like a note's, its icon above its page count (when the full-text index has it)
    pages = _pages(v)
    attach = [f'<a class="lpdf" href="{pdf_href}" title="Open the PDF{f" ({pages} pages)" if pages else ""}: {escape(v["pdf"])}">'
              f'{ICONS["open"]}{f"<span>{pages}p</span>" if pages else ""}</a>'] if pdf_href else []
    open_pdf = (f'<a class="att-pdf" href="{pdf_href}" title="Open the PDF">{ICONS["open"]}</a>' if pdf_href else "")
    for slot in v.get("layout") or "N" * len(notes) + "I" * len(images):
        if slot == "N":
            i, n = notes.pop(0)
            tip = escape(n if len(n) <= 400 else n[:400] + "…")
            if dynamic:
                attach.append(f'<span class="note lnote" data-i="{i}" title="{tip}">{ICONS["note"]}'
                              f'<span class="note-text" hidden>{escape(n)}</span>{open_pdf}'
                              f'<button class="note-del" data-i="{i}" title="Delete this note">×</button></span>')
            else:
                attach.append(f'<span class="note lnote" title="{tip}">{ICONS["note"]}</span>')
            continue
        img = images.pop(0)
        ver = (v.get("image_ver") or {}).get(img)
        src = (f"/files/{_q(cat)}/{_q(img)}" + (f"?v={ver}" if ver else "")) if dynamic else f"{static_prefix}{_q(cat)}/{_q(img)}"
        if dynamic:  # click: mark-up editor; the small buttons open the PDF / delete
            attach.append(f'<span class="limg" data-file="{escape(img)}"><img loading="lazy" src="{src}" alt="" '
                          f'data-file="{escape(img)}" title="Click to mark up">{open_pdf}'
                          f'<button class="img-del" data-file="{escape(img)}" title="Delete this image">×</button></span>')
        else:
            im = f'<img loading="lazy" src="{src}" alt="">'
            attach.append(f'<a href="{pdf_href}">{im}</a>' if pdf_href else im)
    tools = ""
    if dynamic:
        pend = v.get("pending")
        tools = ('<div class="tools">' + _complete_btn(v) +
                 f'<button data-act="pending" data-on="{0 if pend else 1}" title="{"Remove from pending" if pend else "Mark as pending"}">{ICONS["play" if pend else "pause"]}</button>'
                 f'<button data-act="note" title="Add a note">{ICONS["note"]}</button>'
                 f'<button data-act="copy" title="Copy BibTeX (Shift-click: LaTeX-encoded)">{ICONS["copy"]}</button>'
                 + (f'<button data-act="reveal" title="Show PDF in folder">{ICONS["folder"]}</button>' if v["pdf"] else '') +
                 f'<button data-act="edit" title="Edit (or double-click the row)">{ICONS["edit"]}</button>'
                 + ('' if v["pdf"] else f'<button data-act="attach" title="Attach a PDF">{ICONS["plus"]}</button>') +
                 f'<button data-act="delete" title="Delete entry">{ICONS["trash"]}</button></div>')
    tools_head = tools.replace('<div class="tools">', '<div class="tools tools-head">', 1)  # the same toolbar at the row's start
    # Author | Year | Theme: the key itself, split over three cells (author right-aligned, theme left-aligned,
    # the dashes ride on author / theme, the year column is exactly four digits wide: no gaps) so the columns line up and still read as one key; click to copy it
    k_author, k_year, k_theme, k_suffix = BibUtils.analyse_citation_key(v["key"])
    # the text sits in a span: only the text (not the whole cell) is the hover / click target
    kd = f' data-key="{escape(v["key"])}" title="Click to copy"'
    def kt(text): return f'<span class="ktext"{kd}>{escape(text)}</span>'
    if k_author:
        kcells = (f'<td class="c-author kpart">{kt(k_author + "-")}</td>'
                  f'<td class="c-year kpart">{kt(k_year)}</td>'
                  f'<td class="c-theme kpart">{kt("-" + k_theme + k_suffix)}</td>')
    else:  # not an Author-Year-Theme key: show it whole
        kcells = f'<td class="c-author kpart" colspan="3" style="text-align:left">{kt(v["key"])}</td>'
    return (f'<tr class="{cls}" data-key="{escape(v["key"])}" data-category="{escape(cat)}" data-theme="{escape(v["theme"])}" '
            f'data-q="{escape(_hay(v))}">'
            # the hover toolbar at both ends of the row: right after the star, and over the attachments
            f'<td class="c-star">{star}{tools_head}</td>'
            + kcells +
            (f'<td class="c-cat"><a class="cat-link" href="{_cat_href(cat, dynamic)}" target="_self">{escape(cat.replace("-", " "))}</a></td>' if with_cat else "") +
            f'<td class="c-venue" title="{escape(v.get("venue", ""))}">{escape(v.get("venue", ""))}</td>'
            # tags follow the title inside its two-line box: one that does not fit falls to a hidden third line
            f'<td class="c-title" title="{title}"><div class="ltitle">{tlink}{tag_html}</div></td>'
            f'<td class="c-attach"><div class="lthumbs">{"".join(attach)}</div>{tools}</td></tr>')


LIST_COLS = [("star", '<span class="star-badge">★</span>'), ("author", "Author-"), ("year", "Year"), ("theme", "-Theme"), ("venue", "Venue"),
             ("title", "Title"), ("attach", "Attachments")]


def list_view(views, dynamic, static_prefix="", with_cat=False) -> str:
    """with_cat: all-categories pages (home, search) add a Category column after the key."""
    cols = LIST_COLS[:4] + [("cat", "Category")] + LIST_COLS[4:] if with_cat else LIST_COLS
    # the star header sorts starred first (click again: last; third time: default order)
    star_tip = ' title="Sort by star"'
    head = "".join(f'<th class="c-{c}" data-col="{c}"{"" if c == "attach" else " data-sort"}'
                   f'{star_tip if c == "star" else ""}>{label}</th>' for c, label in cols)
    rows = "".join(list_row(v, dynamic, static_prefix, with_cat) for v in views)
    return f'<div class="list-view"><table class="ltable"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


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


def _starred_box(starred, dynamic, static_prefix=""):
    """The Starred box at the top of a page (a copy of each starred card; the card also stays in its own
    theme / category) and its sidebar link. Returns ("", "") when nothing is starred."""
    if not starred:
        return "", ""
    box = (f'<span id="__starred"></span><div class="theme-box starred-box"><h2><span class="theme-star static">★</span>Starred<span class="tcount">{len(starred)}</span>'
           + ('<button class="unstar-all" title="Unstar every starred entry shown now (what the filters and search let through)">Unstar all</button>' if dynamic else "")
           + "</h2>" + "\n".join(card(v, dynamic, static_prefix) for v in starred) + "</div>")
    link = (f'<p class="starred-link {_has(starred)}"><a href="#__starred" target="_self">'
            f'<b>★ Starred</b><span class="n">{len(starred)}</span></a></p>')
    return box, link


def category_body(store, name, dynamic=True, static_prefix=""):
    cat = store.categories[name]
    groups = {}
    for e in cat.lib.entries:
        v = store.entry_view(cat, e)
        groups.setdefault(v["theme"], []).append(v)
    allv = [v for vs in groups.values() for v in vs]
    content, sidebar = [], [_filters(allv)]
    content.append(_page_head(name.replace("-", " "), len(allv), rename=dynamic))
    content.append('<div id="search-head" class="theme-box search-box" hidden><h2><span><span class="n">0</span> matching entries</span></h2></div>')
    box, link = _starred_box([v for theme in sorted(groups) for v in groups[theme] if v["star"]], dynamic, static_prefix)
    content += [box] if box else []
    sidebar += [link] if link else []
    star_themes = store.starred_themes(name)
    for theme in sorted(groups, key=lambda t: (t not in star_themes, t)):  # starred themes first
        vs = groups[theme]
        st_on = theme in star_themes
        tbtn = (f'<button class="theme-star" data-theme="{escape(theme)}" data-on="{0 if st_on else 1}" '
                f'title="{"Unstar" if st_on else "Star"} theme">{"★" if st_on else "☆"}</button>') if dynamic else (
                '<span class="theme-star static">★</span>' if st_on else "")
        rbtn = (f'<button class="theme-rename" data-theme="{escape(theme)}" title="Rename theme (changes the citation keys)">'
                f'{ICONS["edit"]}</button>') if dynamic else ""
        content.append(f'<span id="{escape(theme)}"></span><div class="theme-box{" theme-starred" if st_on else ""}">'
                       f'<h2>{tbtn}{escape(theme.replace("-", " "))}<span class="tcount">{len(vs)}</span>{rbtn}</h2>')
        ordered = sorted(vs, key=lambda v: not v["star"])  # starred first, otherwise bib order
        content += [card(v, dynamic, static_prefix) for v in ordered]
        content.append("</div>")
        cls = (_has(vs) + (" theme-starred-link" if st_on else "")).strip()
        mark = "★ " if st_on else ""
        sidebar.append(f'<p class="{cls}"><a href="#{escape(theme)}" target="_self">{mark}{escape(theme.replace("-", " "))}'
                       f'<span class="n">{len(vs)}</span></a></p>')
    content.append(list_view([v for t in sorted(groups, key=lambda t: (t not in star_themes, t)) for v in groups[t]],
                             dynamic, static_prefix))
    return "\n".join(sidebar), "\n".join(content)


VIEW_SWITCH = ('<span class="zoom viewsw"><button type="button" data-view="gallery" aria-label="Gallery view" data-tip="Gallery view">'
               + ICONS["gallery"] + '</button><button type="button" data-view="list" aria-label="List view" data-tip="List view (columns)">'
               + ICONS["list"] + '</button></span>')


# sidebar: pinned (in the layout) or hidden (opens floating over the page from the round button top-left)
SB_TOGGLE = ('<button type="button" id="sbtoggle" aria-label="Hide or pin the sidebar">'
             f'<span class="sb-ic-hide">{ICONS["sidebar"]}</span><span class="sb-ic-pin">{ICONS["pin"]}</span></button>')
# floating controls of the page: open the hidden sidebar (top-left), row height (top-right)
PAGE_CONTROLS = ('<button type="button" id="sbopen" aria-label="Show the sidebar" data-tip="Show the sidebar">'
                 '<svg viewBox="0 0 8 16" width="8" height="16" fill="none" stroke="currentColor" stroke-width="1.5" '
                 'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 4.5L6 8l-3.5 3.5"/></svg></button>'
                 '<div id="zoombtns"><button type="button" class="roundbtn zreset" data-zoom="reset" aria-label="Reset row height">'
                 + ICONS["reset"] + '</button>'
                 '<button type="button" class="roundbtn" data-zoom="-1" aria-label="Shorter rows" data-tip="Shorter rows">−</button>'
                 '<button type="button" class="roundbtn" data-zoom="1" aria-label="Taller rows" data-tip="Taller rows">+</button></div>')

# colour theme: a round button bottom-left; each click System (default: follows the OS) -> Light -> Dark
THEME_BTN = ('<button type="button" id="themebtn" class="roundbtn" aria-label="Colour theme">'
             + "".join(f'<span class="th-{k}">{ICONS[ic]}</span>' for k, ic in (("system", "system"), ("light", "sun"), ("dark", "moon")))
             + '</button>')

ALL = "__all"            # `current` of the All Entries page ("" = the landing page)
STATIC_ALL = "_all.html"  # its file in the static export


def _nav(store, current, dynamic):
    """current: a category name, ALL (every entry of every category) or "" (the landing page: tiles only).
    The gallery / list switch hides itself on pages without entries (CSS)."""
    sw = VIEW_SWITCH
    label = {"": "Landing Page", ALL: "All Entries"}.get(current) or current.replace("-", " ")
    stars = store.starred_categories()
    cats = cat_order(store.categories, stars)  # starred first, each marked with a star on its left
    if not dynamic:
        # a star column only when some category is starred, so the names stay left-aligned
        slot = (lambda c: f'<span class="navstar">{"★" if c in stars else ""}</span>') if stars else (lambda c: "")
        opts = (f'<p><a href="index.html" target="_self">{slot("")}<i>Landing Page</i></a></p>'
                f'<p><a href="{STATIC_ALL}" target="_self">{slot("")}<i>All Entries</i></a></p>' + "".join(
            f'<p><a href="{_q(c)}.html" target="_self">{slot(c)}{escape(c.replace("-", " "))}</a></p>' for c in cats))
        return (f'<div class="nav"><a href="index.html" target="_self"><b>BibGallery</b></a>{sw}{SB_TOGGLE}</div>'
                f'<details><summary>{escape(label)}</summary>{opts}</details><hr>')
    opts = "".join(f'<option value="{escape(c)}"{" selected" if c == current else ""}{" data-star" if c in stars else ""}>'
                   f'{escape(c.replace("-", " "))}</option>' for c in cats)
    # the two pages across categories first: the landing page ("/") and All Entries ("/all")
    opts = (f'<option value=""{" selected" if not current else ""}>Landing Page</option>'
            f'<option value="{ALL}"{" selected" if current == ALL else ""}>All Entries</option>' + opts)
    current = "" if current == ALL else current
    return ('<div class="nav"><span id="live" title="Live updates"></span><a href="/" target="_self"><b>BibGallery</b></a>'
            + sw + SB_TOGGLE + '</div>'
            + f'<select id="catsel">{opts}</select>' +
            f'<form action="/search" target="_self" class="qform"><input name="q" placeholder="{"Search this category…" if current else "Search all…"}" autocomplete="off">'
            '<button type="button" class="qclear" title="Clear search (Esc)" aria-label="Clear search" hidden>×</button></form>'
            '<button id="newentry" class="wide" title="Add an entry from a PDF, DOI, arXiv ID or BibTeX">＋ New entry</button><hr>')


FILTER_JS = """<style>html.bg-prefilter body { visibility: hidden; }</style><script>
// Colour theme (static/theme.js keeps it): the round button bottom-left goes System -> Light -> Dark.
(function () {
  var NAME = { system: "System (follows the OS)", light: "Light", dark: "Dark" };
  function tip() {
    var b = document.getElementById("themebtn"), T = window.bgTheme;
    if (b && T) b.dataset.tip = "Theme: " + NAME[T.pref()] + "\\nClick for " + NAME[T.next()].replace(/ \\(.*/, "");
  }
  if (window.bgTheme) window.bgTheme.onChange(tip);
  document.addEventListener("DOMContentLoaded", tip);
  document.addEventListener("click", function (e) {
    if (!(e.target.closest && e.target.closest("#themebtn")) || !window.bgTheme) return;
    window.bgTheme.set(window.bgTheme.next());
  });
})();
// The page stays invisible until the filters have been applied once (no flash of every entry first);
// a safety timer shows it anyway should a script fail.
document.documentElement.classList.add("bg-prefilter");
setTimeout(function () { document.documentElement.classList.remove("bg-prefilter"); }, 3000);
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
  // the filters belong to the browser tab: every page opened in it (category, All Entries, Landing Page, search)
  // shares them while the tab is open (sessionStorage); a new tab starts at DEF
  function skey(f) { return "bg-filter-" + f; }
  try { for (var o in DEF) localStorage.removeItem("bg-filter-" + o); } catch (e) {}  // once saved per browser
  function state() {
    if (override) return override;
    var s = {};
    for (var f in DEF) {
      var v = null;
      try { v = sessionStorage.getItem(skey(f)); } catch (e) {}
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
    document.querySelectorAll(".vis-noun").forEach(function (el) { el.textContent = total === 1 ? "entry" : "entries"; });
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
    var sum = counts.reduce(function (a, b) { return a + b; }, 0);  // the "All Entries · N" link: the same filters
    document.querySelectorAll(".all-count").forEach(function (el) { el.textContent = sum; });
    tiles.forEach(function (t, i) {
      var n = counts[i];
      t.classList.toggle("f-out", n === 0);
      setCount(t.querySelector(".cnt"), n + (n === 1 ? " entry" : " entries"));
      var bar = t.querySelector(".bar i"); if (bar) bar.style.width = (100 * n / most).toFixed(1) + "%";
    });
    // the filters' own counts: entries with that flag that the other filters (and the search) let through,
    // each entry once (a starred card also sits in its theme), so a count matches what "Only" would show
    var others = function (f) { var o = {}; for (var g in s) if (g !== f) o[g] = s[g]; return o; };
    document.querySelectorAll(".filter[data-f]").forEach(function (row) {
      var f = row.dataset.f, o = others(f), seen = {}, n = 0;
      var cards = document.querySelectorAll(".entry[data-key]");
      if (cards.length) {
        cards.forEach(function (e) {
          var k = e.dataset.key;
          if (seen[k] || !e.classList.contains(CLS[f]) || !matches(e)) return;
          if (!pass(o, function (g) { return e.classList.contains(CLS[g]); })) return;
          seen[k] = 1; n++;
        });
      } else {  // home page: from the tiles' flag digits
        tiles.forEach(function (t) {
          var d = t.dataset.flags;
          for (var k = 0; k < d.length; k++) {
            var x = +d[k];
            if ((x & BIT[f]) && pass(o, function (g) { return (x & BIT[g]) !== 0; })) n++;
          }
        });
      }
      setCount(row.querySelector(".count"), n);
    });
    if (window.bgFitCards) window.bgFitCards();
    document.documentElement.classList.remove("bg-prefilter");
  };
  // why an entry is filtered out: ["Pending: hidden", "Only my work", "search"] (empty = it is shown)
  window.bgFilterReason = function (e) {
    var s = state(), out = [], NAME = { incomplete: "Incomplete", mine: "My work", pending: "Pending" };
    for (var f in s) {
      var has = e.classList.contains(CLS[f]);
      if (s[f] === "hide" && has) out.push(NAME[f] + ": hidden");
      if (s[f] === "only" && !has) out.push("Only " + NAME[f].toLowerCase());
    }
    if (!matches(e)) out.push("the search");
    return out;
  };
  window.bgFilterShowAll = function () { override = { incomplete: "show", mine: "show", pending: "show" }; window.bgSyncFilter(); };
  document.addEventListener("click", function (e) {
    var b = e.target.closest && e.target.closest(".filter[data-f] button[data-v]");
    if (!b) return;
    override = null;
    try { sessionStorage.setItem(skey(b.closest(".filter").dataset.f), b.dataset.v); } catch (err) {}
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
  var k = e.target.closest && e.target.closest(".title-box h4 .s, .ltable .ktext");
  if (!k) return;
  e.preventDefault(); e.stopPropagation();
  var key = k.dataset.key || k.textContent.trim();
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
// Rows shorter than 50%: hovering a card shows it at the 50% height (200px) for its full information,
// floating over the row below (CSS .peek: a negative bottom margin keeps the layout as it is).
(function () {
  var cur = null, timer = 0;
  function fitOne(b) {  // the line fitting of bgFitCards, for one card at its current size
    var t = b.querySelector("h4 a, h4 .t"); if (!t) return;
    t.style.removeProperty("-webkit-line-clamp");
    var cs = getComputedStyle(b), r = b.getBoundingClientRect(), h = b.querySelector("h4").getBoundingClientRect();
    var f = b.querySelector(".card-foot"), fr = f && f.offsetParent ? f.getBoundingClientRect() : null;
    var top = r.top + parseFloat(cs.borderTopWidth) + parseFloat(cs.paddingTop);
    var bottom = fr ? fr.top : r.bottom - parseFloat(cs.borderBottomWidth) - parseFloat(cs.paddingBottom);
    var over = function () { var hh = b.querySelector("h4").getBoundingClientRect(); return (bottom - hh.bottom) < (hh.top - top) - 1; };
    var n = parseInt(getComputedStyle(t).webkitLineClamp, 10) || 4;
    while (n > 1 && over()) { n--; t.style.setProperty("-webkit-line-clamp", String(n), "important"); }
  }
  function small() { return (parseInt(document.documentElement.dataset.rowzoom, 10) || 50) < 50; }
  function leave() {
    clearTimeout(timer);
    if (cur) { var b = cur; cur = null; b.classList.remove("peek"); fitOne(b); }
  }
  document.addEventListener("pointerover", function (e) {
    var b = e.target.closest && e.target.closest(".title-box");
    if (b === cur) return;
    leave();
    if (!b || !small() || document.documentElement.dataset.view === "list") return;
    timer = setTimeout(function () { cur = b; b.classList.add("peek"); fitOne(b); }, 120);
  });
  document.addEventListener("pointerleave", leave);
  window.addEventListener("blur", leave);
  document.addEventListener("click", function (e) { if (e.target.closest && e.target.closest("button[data-zoom]")) leave(); }, true);
})();
document.addEventListener("DOMContentLoaded", function () {
  window.bgFitCards();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(window.bgFitCards);
});
// Gallery / list view (category pages). Remembered per browser; the list's sort column too.
(function () {
  var V = "gallery", SORT = null;
  try { V = localStorage.getItem("bg-view") === "list" ? "list" : "gallery"; } catch (e) {}
  try { SORT = JSON.parse(localStorage.getItem("bg-list-sort") || "null"); } catch (e) {}
  document.documentElement.dataset.view = V;
  function paint() {
    document.querySelectorAll("button[data-view]").forEach(function (b) { b.classList.toggle("on", b.dataset.view === V); });
    // the tab icon follows the view: patchwork (gallery) or bullet points (list), where there is a list
    var ic = document.querySelector("link[rel=icon]");
    if (ic) ic.href = ic.href.replace(/(app|list)-icon\.svg$/, V === "list" && document.querySelector(".list-view") ? "list-icon.svg" : "app-icon.svg");
    document.querySelectorAll(".ltable th[data-sort]").forEach(function (th) {
      th.classList.toggle("asc", !!SORT && SORT.col === th.dataset.col && SORT.dir > 0);
      th.classList.toggle("desc", !!SORT && SORT.col === th.dataset.col && SORT.dir < 0);
    });
  }
  function cellText(tr, col) {
    if (col === "star") return tr.classList.contains("starred") ? "0" : "1";
    var td = tr.querySelector("td.c-" + col);
    return td ? td.textContent.trim().toLowerCase() : "";
  }
  window.bgSortList = function () {  // also after a live refresh (new table from the server)
    paint();
    document.querySelectorAll(".ltable tbody").forEach(function (tb) {
      var rows = Array.prototype.slice.call(tb.children);
      rows.forEach(function (r, i) { if (r.dataset.i == null) r.dataset.i = i; });
      rows.sort(function (a, b) {
        if (SORT) {
          var x = cellText(a, SORT.col), y = cellText(b, SORT.col);
          if (x !== y) return (x < y ? -1 : 1) * SORT.dir;
        }
        return a.dataset.i - b.dataset.i;  // server order: starred themes first, then by theme, bib order
      });
      rows.forEach(function (r) { tb.appendChild(r); });
    });
  };
  document.addEventListener("click", function (e) {
    var b = e.target.closest && e.target.closest("button[data-view]");
    if (b) {
      V = b.dataset.view; document.documentElement.dataset.view = V;
      try { localStorage.setItem("bg-view", V); } catch (err) {}
      paint(); if (V === "gallery" && window.bgFitCards) window.bgFitCards();
      return;
    }
    var th = e.target.closest && e.target.closest(".ltable th[data-sort]");
    if (th) {  // click: ascending, again: descending, third time: back to the default order
      var c = th.dataset.col;
      SORT = !SORT || SORT.col !== c ? { col: c, dir: 1 } : SORT.dir > 0 ? { col: c, dir: -1 } : null;
      try { localStorage.setItem("bg-list-sort", JSON.stringify(SORT)); } catch (err) {}
      window.bgSortList();
      return;
    }
    // list view: a sidebar theme link jumps to that theme's first row
    var a = e.target.closest && e.target.closest("#themes p a[href^='#']");
    if (a && V === "list" && document.querySelector(".list-view")) {
      e.preventDefault();
      var id = decodeURIComponent(a.getAttribute("href").slice(1));
      var rows = document.querySelectorAll(".ltable tr.entry:not(.f-out)"), row = null;
      var hit = function (r) {  // a theme, Starred, or (all-categories pages, anchors "cat-<name>") a category
        return id === "__starred" ? r.classList.contains("starred")
          : a.dataset.cat != null ? r.dataset.category === a.dataset.cat : r.dataset.theme === id;
      };
      for (var i = 0; i < rows.length && !row; i++) if (hit(rows[i])) row = rows[i];
      if (!row) return;
      row.scrollIntoView({ block: "start" });
      document.querySelectorAll(".ltable tr.hl").forEach(function (r) { r.classList.remove("hl"); });
      rows.forEach(function (r) { if (hit(r)) r.classList.add("hl"); });
      setTimeout(function () { document.querySelectorAll(".ltable tr.hl").forEach(function (r) { r.classList.remove("hl"); }); }, 1600);
    }
  });
  document.addEventListener("DOMContentLoaded", window.bgSortList);
})();
// Sidebar: pinned or hidden (remembered). Hidden, the round button top-left opens it floating over the
// page; the toggle in its header then pins it again. Click outside or Esc closes the floating sidebar.
(function () {
  var M = "pinned";
  try { M = localStorage.getItem("bg-sidebar") === "hidden" ? "hidden" : "pinned"; } catch (e) {}
  var root = document.documentElement;
  root.dataset.sidebar = M;
  function paint() {
    var t = document.getElementById("sbtoggle");
    if (t) t.dataset.tip = M === "pinned" ? "Hide the sidebar" : "Pin the sidebar";
  }
  function set(m) {
    M = m; root.dataset.sidebar = m; root.classList.remove("sb-open");
    try { localStorage.setItem("bg-sidebar", m); } catch (e) {}
    paint(); if (window.bgFitCards) setTimeout(window.bgFitCards, 250);
  }
  document.addEventListener("click", function (e) {
    var t = e.target.closest && e.target.closest("#sbtoggle, #sbopen");
    if (t && t.id === "sbtoggle") { set(M === "pinned" ? "hidden" : "pinned"); return; }
    if (t) { root.classList.toggle("sb-open"); return; }
    if (M === "hidden" && root.classList.contains("sb-open") && !(e.target.closest && e.target.closest(".sidebar, .modal-bg")))
      root.classList.remove("sb-open");
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && root.classList.contains("sb-open") && !document.querySelector(".modal-bg")) root.classList.remove("sb-open");
  });
  document.addEventListener("DOMContentLoaded", paint);
})();
// Back to top: a round button bottom-right once the gallery / list is scrolled down (live and static pages).
document.addEventListener("DOMContentLoaded", function () {
  var main = document.querySelector("main.content"); if (!main) return;
  var b = document.createElement("button");
  b.type = "button"; b.id = "totop"; b.className = "roundbtn"; b.title = "Back to top"; b.setAttribute("aria-label", "Back to top");
  b.innerHTML = '<svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 13V3.5M3.8 7.5L8 3.3l4.2 4.2"/></svg>';
  document.body.appendChild(b);
  function sync() { b.classList.toggle("on", main.scrollTop > Math.max(400, main.clientHeight * 0.6)); }
  main.addEventListener("scroll", sync, { passive: true });
  b.addEventListener("click", function () { main.scrollTo({ top: 0, behavior: "smooth" }); });
  sync();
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
      b.dataset.tip = b.dataset.zoom === "reset" ? "Back to 50% (now " + Z + "%)"
        : (b.dataset.zoom === "1" ? "Taller rows" : "Shorter rows") + " (now " + Z + "%; text size stays the same)";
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
    if (b.dataset.zoom === "reset") Z = 50; else Z += 10 * parseInt(b.dataset.zoom, 10);
    apply(); window.bgFitCards();
    try { localStorage.setItem("bg-rowzoom", String(Z)); } catch (err) {}
  });
  document.addEventListener("DOMContentLoaded", apply);
})();
</script>"""


def page(title, sidebar, content, dynamic, category=""):
    script = ('<link rel="stylesheet" href="/static/imgedit.css"><script src="/static/icons.js" defer></script><script src="/static/imgedit.js" defer></script>'
              '<script src="/static/bibhl.js" defer></script><script src="/static/gallery.js" defer></script>' if dynamic else "") + FILTER_JS
    font_base = "/static/fonts/" if dynamic else "../server/static/fonts/"
    script = (f'<script src="{font_base[:-6]}hidescroll.js" defer></script>'
              f'<script src="{font_base[:-6]}dropdown.js" defer></script>' + script)  # one dropdown look
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link rel="icon" type="image/svg+xml" href="{font_base[:-6]}app-icon.svg">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<base target="_blank">
<style data-bg-native>{_css(font_base)}</style>
<script src="{font_base[:-6]}theme.js"></script>
{script}
</head>
<body data-category="{escape(category)}">
<div class="layout">
<nav class="sidebar">{sidebar}</nav>{PAGE_CONTROLS}{THEME_BTN}
<main class="content">{content}</main>
</div>
</body>
</html>"""


def category_page(store, name, dynamic=False, static_prefix=""):
    sb, content = category_body(store, name, dynamic, static_prefix)
    return page(name, _nav(store, name, dynamic) + '<div id="themes">' + sb + "</div>", content, dynamic, name)


def _cat_href(name, dynamic):
    return f"/c/{_q(name)}" if dynamic else f"{_q(name)}.html"


def _cat_star(name, on, dynamic):
    """The star of a category (landing page tiles, All Entries headings), like a theme's."""
    if dynamic:
        return (f'<button class="theme-star cat-star" data-category="{escape(name)}" data-on="{0 if on else 1}" '
                f'title="{"Unstar" if on else "Star"} category">{"★" if on else "☆"}</button>')
    return '<span class="theme-star static">★</span>' if on else ""


def cat_order(names, starred) -> list:
    """Categories as the landing / All Entries pages show them: starred first, then by name."""
    return sorted(names, key=lambda n: (n not in starred, n))


def _by_category(results, dynamic, static_prefix="", starred=frozenset()):
    """All-categories pages: one card box per category (starred categories first), then the same entries as
    one list (with a Category column). Returns (content html parts, sidebar links)."""
    groups = {}
    for v in results:
        groups.setdefault(v["category"], []).append(v)
    parts, links = [], []
    order = cat_order(groups, starred)
    for name in order:
        vs, anchor, on = groups[name], "cat-" + name, name in starred
        label = escape(name.replace("-", " "))
        parts.append(f'<span id="{escape(anchor)}"></span><div class="theme-box{" theme-starred" if on else ""}"><h2>{_cat_star(name, on, dynamic)}'
                     f'<a class="cat-link" href="{_cat_href(name, dynamic)}" '
                     f'target="_self" title="Open {label}">{label}</a><span class="tcount">{len(vs)}</span></h2>'
                     + "\n".join(card(v, dynamic, static_prefix) for v in vs) + "</div>")
        pcls, mark = (' class="theme-starred-link"', "★ ") if on else ("", "")
        links.append(f'<p{pcls}><a href="#{escape(anchor)}" target="_self" data-cat="{escape(name)}">'
                     f'{mark}{label}<span class="n">{len(vs)}</span></a></p>')
    if groups:
        parts.append(list_view([v for name in order for v in groups[name]], dynamic, static_prefix, with_cat=True))
    return parts, links


def _all_entries(store):
    """Every entry, by category; within one: starred first, then by theme and key."""
    out = []
    for name, cat in sorted(store.categories.items()):
        vs = [store.entry_view(cat, e) for e in cat.lib.entries]
        vs.sort(key=lambda v: (not v["star"], v["theme"], v["key"]))
        out += vs
    return out


def index_page(store, static=False):
    sb, content = index_body(store, not static)
    return page("BibGallery", _nav(store, "", not static) + '<div id="themes">' + sb + "</div>", content, not static)


def all_page(store, static=False, static_prefix=""):
    sb, content = all_body(store, not static, static_prefix)
    return page("All Entries", _nav(store, ALL, not static) + '<div id="themes">' + sb + "</div>", content, not static)


def _page_head(title, n, rename=False):
    """The title box at the top of a page of entries: its name and how many entries are shown (the filters
    keep the count up to date). rename: a category page on the live server, with a pencil to rename it."""
    rbtn = (f'<button type="button" id="catrename" title="Rename this category">{ICONS["edit"]}</button>'
            if rename else "")
    return (f'<div class="theme-box search-box page-head"><h2><span>{escape(title)} · <span class="vis-total">{n}</span> '
            f'<span class="vis-noun">{"entry" if n == 1 else "entries"}</span></span>{rbtn}</h2></div>')


def all_body(store, dynamic=True, static_prefix=""):
    """All Entries page: (sidebar: filters + Starred + category links, content: the starred entries of every
    category, then every entry as cards by category, and as one list with a Category column)."""
    allv = _all_entries(store)
    parts, links = _by_category(allv, dynamic, static_prefix, store.starred_categories())
    head = _page_head("All Entries", len(allv))
    box, link = _starred_box([v for v in allv if v["star"]], dynamic, static_prefix)
    return _filters(allv) + link + "".join(links), head + box + "\n".join(parts)


TYPE_LABELS = [("article", "Journal articles"), ("inproceedings", "Conference papers"), ("chapter", "Chapters"),
               ("book", "Books"), ("thesis", "Theses"), ("misc", "Misc"), ("others", "Other")]


def _overview(store) -> str:
    """Landing page: the library at a glance, one compact panel -- on the left a row of counts (the shares as
    thin meters) over two quiet lines of the rest, on the right entries by year, the panel's full height."""
    st = store.stats()
    n = st["entries"] or 1
    try:
        from . import fulltext
        counts = fulltext.page_counts()
        pages = sum(counts.get(e.key, 0) for _, e in store.all_entries())
    except Exception:
        pages = 0
    fmt = lambda x: f"{x:,}"
    pl = lambda x, one, many: f"{fmt(x)} {one if x == 1 else many}"

    def tile(label, value, sub="", share=None):
        meter = (f'<span class="ov-pct">{round(100 * share)}%</span>'
                 f'<i class="ov-meter"><i style="width:{100 * share:.1f}%"></i></i>') if share is not None else ""
        return (f'<div class="ov-tile"><div class="ov-k">{label}</div><div class="ov-n">{value}{meter}</div>'
                f'<div class="ov-s">{sub}</div></div>')

    tiles = [
        tile("Entries", fmt(st["entries"]), f'in {pl(st["categories"], "category", "categories")} · {pl(st["themes"], "theme", "themes")}'),
        tile("With PDF", fmt(st["pdf"]), f"{fmt(pages)} pages in all" if pages else "", st["pdf"] / n),
        tile("With abstract", fmt(st["abstract"]), f'{fmt(st["abstract_na"])} N/A' if st["abstract_na"] else "",
             st["abstract"] / n),
        tile("With notes or screenshots", fmt(st["annotated"]),
             f'{pl(st["notes"], "note", "notes")} · {pl(st["images"], "screenshot", "screenshots")}', st["annotated"] / n),
    ]
    flags = [(st["starred"], "★ starred"), (st["pending"], "pending"), (st["incomplete"], "incomplete"), (st["mine"], "my work")]
    line1 = " · ".join(f"<b>{fmt(c)}</b> {w}" for c, w in flags)
    types = " · ".join(f'<b>{fmt(st["types"][t])}</b> {w}' for t, w in TYPE_LABELS if st["types"].get(t))
    # entries by year: the last 30 years (to this year, or a later one an entry has); "…" on the axis line,
    # left of it, when there are older entries; a tick every ten years
    chart = ""
    years = st["years"]
    if years:
        from datetime import date
        hi = max(date.today().year, max(years))
        lo = hi - 29
        by = {y: 0 for y in range(lo, hi + 1)}
        for y in years:
            if y >= lo:
                by[y] += 1
        top = max(by.values()) or 1
        older = sum(1 for y in years if y < lo)
        zero = ' class="z"'  # a year without entries: a faint stub
        bars = "".join(f'<i style="height:{max(4, 100 * c / top):.0f}%"{"" if c else zero} title="{y}: {pl(c, "entry", "entries")}"></i>'
                       for y, c in by.items())
        more = f'<span class="ov-more" title="{pl(older, "entry", "entries")} before {lo}">…</span>' if older else ""
        ticks = "".join(f'<span style="left:{100 * (y - lo + .5) / len(by):.2f}%">{y}</span>'
                        for y in range(lo, hi + 1) if y % 10 == 0)
        chart = (f'<div class="ov-years{" has-more" if older else ""}"><div class="ov-k">By year</div>'
                 f'<div class="ov-plot"><div class="ov-bars">{bars}</div></div>'
                 f'<div class="ov-axis">{more}{ticks}</div></div>')
    return (f'<div class="theme-box ov-box"><h2>Overview</h2><div class="ov-panel"><div class="ov-main">'
            f'<div class="ov-grid">{"".join(tiles)}</div><div class="ov-lines"><p>{line1}</p><p>{types}</p></div></div>'
            f'{chart}</div></div>')


def index_body(store, dynamic=True):
    """Landing page: (sidebar: filters, content: one tile per category; no entries)."""
    static = not dynamic
    rows = []
    cats = store.categories_summary()
    most = max([c["entries"] for c in cats] + [1])
    allv = _all_entries(store)
    views = {}
    for v in allv:
        views.setdefault(v["category"], []).append(v)
    starred = store.starred_categories()
    for c in sorted(cats, key=lambda c: (c["name"] not in starred, c["name"])):  # starred first
        on = c["name"] in starred
        href = f"{_q(c['name'])}.html" if static else f"/c/{_q(c['name'])}"
        n = c["entries"]
        pct = 100 * n / most
        flags = "".join(_flags(v) for v in views.get(c["name"], []))
        rows.append(f'<a class="cat-tile{" starred" if on else ""}" href="{href}" target="_self" data-flags="{flags}">{_cat_star(c["name"], on, dynamic)}'
                    f'<b>{escape(c["name"].replace("-", " "))}</b>'
                    f'<span class="cnt">{n} {"entry" if n == 1 else "entries"}</span>'
                    f'<i class="bar" title="Entries shown, relative to the largest category"><i style="width:{pct:.1f}%"></i></i></a>')
    allhref = STATIC_ALL if static else "/all"
    content = (f'<div class="theme-box cat-box"><h2>Categories<a class="all-link" href="{allhref}" target="_self">'
               f'All Entries · <span class="all-count">{len(allv)}</span> →</a></h2><div class="cat-grid">' + "".join(rows) + "</div></div>")
    return _filters(allv), _overview(store) + content


def search_content(store, q):
    """Search results grouped by category (an empty box lists every entry).
    Returns (results, content html, sidebar html: filters + one link per category with its count)."""
    if not q.strip():
        results = _all_entries(store)
        head = f'All <span class="vis-total">{len(results)}</span> entries'
    else:
        results = store.search(q, limit=1000)
        head = f'<span class="vis-total">{len(results)}</span> result{"" if len(results) == 1 else "s"} for “{escape(q)}”'
    parts, links = _by_category(results, True, starred=store.starred_categories())
    parts.insert(0, f'<div class="theme-box search-box"><h2><span>{head}</span></h2></div>')
    if not results:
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

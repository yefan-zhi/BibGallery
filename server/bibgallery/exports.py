"""<name>.bib / <name>_latex.bib (name: the bib_name setting), downstream copies, selected-bib extraction, static HTML."""

import shutil
from datetime import datetime
from pathlib import Path

import bibtexparser
from bibtexparser.model import Entry, Field

from . import config, render
from .util import BibUtils


def bib_name(settings) -> str:
    """The base name of the merged exports (Tools → Bib name), "library" by default."""
    n = str(settings.get("bib_name") or "").strip()
    return n[:-4] if n.lower().endswith(".bib") else n or config.DEFAULTS["bib_name"]


def joined_names(settings) -> tuple:
    n = bib_name(settings)
    return f"{n}.bib", f"{n}_latex.bib"


def is_latex_source(source: str) -> bool:
    return source == "latex" or str(source).endswith("_latex.bib")


_last_joined_body = None


def dropped_fields(settings) -> set:
    """Fields left out of the exports unless Tools → Export targets ticks them (each its own switch, all off
    by default): BibGallery's own fields (file, star, pending, complete), the abstract, the notes (`biji`)."""
    out = set()
    if not settings.get("export_internal"):
        out |= {"file", "star", "pending", "complete"}
    if not settings.get("export_abstract"):
        out.add("abstract")
    if not settings.get("export_notes"):
        out.add("biji")
    return out


def _slim(lib, drop: set):
    """A copy of a category's library without the dropped fields (the bib on disk keeps them)."""
    blocks = []
    for b in lib.blocks:
        if isinstance(b, Entry) and any(k.lower() in drop for k in b.fields_dict):
            b = Entry(b.entry_type, b.key, [Field(f.key, f.value) for f in b.fields if f.key.lower() not in drop])
        blocks.append(b)
    return bibtexparser.Library(blocks)


def joined_body(store) -> str:
    drop = dropped_fields(store.settings)
    with store.lock:
        return "".join(bibtexparser.write_string(_slim(c.lib, drop)) for _, c in sorted(store.categories.items()))


def rename_exports(store, old: str) -> list:
    """The bib name changed: remove the old generated pair (only files this module wrote), then write the new one."""
    global _last_joined_body
    if bib_name({"bib_name": old}) == bib_name(store.settings):
        return []
    for f in joined_names({"bib_name": old}):
        p = config.ROOT / f
        try:
            if p.read_text(encoding="utf-8", errors="replace").startswith("% Generated"):
                p.unlink()
        except OSError:
            pass
    _last_joined_body = None
    return export_all(store, force=True)


def export_all(store, force=False) -> list:
    """Write <name>.bib + <name>_latex.bib (only if content changed) and copy to targets."""
    global _last_joined_body
    JOINED, JOINED_LATEX = joined_names(store.settings)
    msgs = []
    body = joined_body(store)
    root = config.ROOT
    if not force:
        if _last_joined_body is None and (root / JOINED).exists():
            existing = (root / JOINED).read_text(encoding="utf-8")
            _last_joined_body = existing.split("\n\n", 1)[1] if existing.startswith("% Generated") else existing
        if body == _last_joined_body:
            return ["unchanged"]
    header = "% Generated on " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n\n"
    (root / JOINED).write_text(header + body, encoding="utf-8")
    (root / JOINED_LATEX).write_text(BibUtils.utf8_to_latex_string(header + body), encoding="utf-8")
    _last_joined_body = body
    msgs.append(f"wrote {JOINED} and {JOINED_LATEX}")
    msgs += copy_targets(store.settings)
    for m in msgs:
        store.note(m)
    return msgs


def copy_targets(settings, only_enabled=True) -> list:
    msgs = []
    joined, joined_latex = joined_names(settings)
    for t in settings.get("exports", []):
        if only_enabled and not t.get("enabled", True):
            continue
        src = config.ROOT / (joined_latex if is_latex_source(t.get("source", "bib")) else joined)
        label = t.get("name") or t.get("target")
        try:
            dst = config.resolve_target(t, settings)
        except ValueError as e:
            msgs.append(f"! skip {label}: {e}")
            continue
        if dst.is_dir():  # a folder: the file keeps the source's name
            dst = dst / src.name
        elif dst.suffix.lower() != ".bib":
            msgs.append(f"! skip {label}: folder missing ({dst})")
            continue
        if not dst.parent.is_dir():
            msgs.append(f"! skip {label}: folder missing ({dst.parent})")
            continue
        shutil.copy(src, dst)
        msgs.append(f"copied {src.name} -> {t.get('name') or dst}")
    return msgs


def extract_selected(store, text: str, kind: str) -> dict:
    keys = BibUtils.keys_from_typ_text(text) if kind == "typ" else BibUtils.keys_from_tex_text(text)
    body = joined_body(store)
    known = store.all_keys()
    selected = BibUtils.keys_to_bib_string(keys, body)
    SELECTED, SELECTED_LATEX = f"{bib_name(store.settings)}_selected.bib", f"{bib_name(store.settings)}_latex_selected.bib"
    (config.ROOT / SELECTED).write_text(selected, encoding="utf-8")
    (config.ROOT / SELECTED_LATEX).write_text(BibUtils.utf8_to_latex_string(selected), encoding="utf-8")
    return {"keys": keys, "missing": [k for k in keys if k not in known],
            "written": [SELECTED, SELECTED_LATEX]}


def write_static(store, categories=None):
    out_dir = config.ROOT / store.settings.get("static_html_dir", "_html")
    out_dir.mkdir(exist_ok=True)
    rel = Path(*[".."] * len(out_dir.relative_to(config.ROOT).parts)) / store.root.relative_to(config.ROOT)
    prefix = rel.as_posix().rstrip("/") + "/" if rel.as_posix() not in ("", ".") else ""
    with store.lock:
        names = categories or list(store.categories)
        for name in names:
            if name in store.categories:
                html = render.category_page(store, name, static_prefix=prefix)
                (out_dir / f"{name}.html").write_text(html, encoding="utf-8")
            else:
                (out_dir / f"{name}.html").unlink(missing_ok=True)
        (out_dir / "index.html").write_text(render.index_page(store, static=True), encoding="utf-8")
        (out_dir / render.STATIC_ALL).write_text(render.all_page(store, static=True, static_prefix=prefix), encoding="utf-8")

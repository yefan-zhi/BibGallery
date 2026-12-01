"""yefan.bib / yefan_latex.bib, downstream copies, selected-bib extraction, static HTML."""

import shutil
from datetime import datetime
from pathlib import Path

import bibtexparser

from . import config, render
from .util import BibUtils

JOINED = "yefan.bib"
JOINED_LATEX = "yefan_latex.bib"
SELECTED = "yefan_selected.bib"
SELECTED_LATEX = "yefan_latex_selected.bib"

_last_joined_body = None


def joined_body(store) -> str:
    with store.lock:
        return "".join(bibtexparser.write_string(c.lib) for _, c in sorted(store.categories.items()))


def export_all(store, force=False) -> list:
    """Write yefan.bib + yefan_latex.bib (only if content changed) and copy to targets."""
    global _last_joined_body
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
    base = config.box_root(settings)
    for t in settings.get("exports", []):
        if only_enabled and not t.get("enabled", True):
            continue
        src = config.ROOT / t.get("source", JOINED)
        dst = Path(t["target"]) if Path(t["target"]).is_absolute() else base / t["target"]
        if not dst.parent.is_dir():
            msgs.append(f"! skip {t.get('name') or dst}: folder missing")
            continue
        shutil.copy(src, dst)
        msgs.append(f"copied {src.name} -> {t.get('name') or dst}")
    return msgs


def extract_selected(store, text: str, kind: str) -> dict:
    keys = BibUtils.keys_from_typ_text(text) if kind == "typ" else BibUtils.keys_from_tex_text(text)
    body = joined_body(store)
    known = store.all_keys()
    selected = BibUtils.keys_to_bib_string(keys, body)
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

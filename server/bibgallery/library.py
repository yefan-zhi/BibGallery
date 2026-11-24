"""In-memory index of the library + every write operation on it.

Layout:   <library_dir>/<Category>/<Category>.bib  + PDFs + images
Keys:     Author-Year-Theme[-n]
Files:    "<key> <Title>.pdf", images "<key> <Title>.jpg", "...2.jpg", "...3.jpg"
"""

import hashlib
import json
import os
import pathlib
import re
import shutil
import tempfile
import threading
import time
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path

import bibtexparser
from bibtexparser.model import Entry, ExplicitComment, Field

from . import config
from .util import (
    IMG_EXT,
    author_matches,
    BibUtils,
    QuickUtils,
    ascii_letters,
    clean_theme,
    first_author_lastname,
    norm_doi,
    short_venue,
    norm_title,
    safe_filename_title,
)

TMP_DIR = Path(tempfile.gettempdir()) / "bibgallery_uploads"
TRASH_NAME = ".trash"
LOCK_NAME = ".bibgallery.lock"
NEW_BIB_COMMENT = "@comment{jabref-meta: databaseType:bibtex;}\n"
FILE_TYPE = {".pdf": "PDF", ".jpg": "JPG image", ".jpeg": "JPG image", ".png": "PNG image",
             ".gif": "GIF image", ".bmp": "BMP image", ".webp": "WEBP image"}


class LibraryError(Exception):
    pass


def split_files(value: str):
    """JabRef file field -> [(desc, path, type)]."""
    out = []
    if not value:
        return out
    for part in value.split(";"):
        if not part.strip():
            continue
        parts = re.split(r"(?<!\\):", part, maxsplit=2)
        if len(parts) != 3:
            parts = (["", part, ""] + [""])[:3]
        out.append(tuple(parts))
    return out


def join_files(files) -> str:
    return ";".join(f"{a}:{b}:{c}" for a, b, c in files)


def field_str(entry: Entry, name: str, default=""):
    f = entry.fields_dict.get(name)
    if f is None:
        for k, v in entry.fields_dict.items():
            if k.lower() == name:
                f = v
                break
    return f.value if f is not None else default


def set_field(entry: Entry, name: str, value: str):
    if name in entry.fields_dict:
        entry.fields_dict[name].value = value
    else:
        entry.set_field(Field(name, value))


def is_flag(entry: Entry, name: str) -> bool:
    return field_str(entry, name).strip().lower() in ("true", "1", "yes")


NOTE_SEP = "\n---\n"  # notes in the `biji` field are separated by a line of three dashes


def get_notes(entry: Entry) -> list:
    raw = field_str(entry, "biji")
    return [n.strip() for n in re.split(r"\n[ \t]*-{3,}[ \t]*\n", raw.replace("\r\n", "\n")) if n.strip()]


def clean_note(text: str) -> str:
    """Keep a note safe inside {...}: braces would unbalance the field, and a dashes-only
    line would split it into two notes."""
    t = (text or "").replace("\r\n", "\n").replace("{", "(").replace("}", ")")
    t = re.sub(r"(?m)^[ \t]*-{3,}[ \t]*$", "—", t)
    return t.strip()


def is_starred(entry: Entry) -> bool:
    return is_flag(entry, "star")


def display_text(s: str) -> str:
    return re.sub(r"<[^>]+>", "", (s or "").replace("{", "").replace("}", "")).strip()


class Category:
    def __init__(self, name: str, directory: Path, bib_path: Path):
        self.name = name
        self.dir = directory
        self.bib_path = bib_path
        self.lib = None
        self.disk_text = ""
        self.sig = None
        self.mtime = 0


class Store:
    def __init__(self):
        self.lock = threading.RLock()
        self.settings = config.load()
        self.categories: dict[str, Category] = {}
        self.version = 0
        self.log = []  # recent messages for the UI
        self.dirty = set()  # categories written by us, consumed by the watcher
        self.theme_stars = {}  # {category: [theme, ...]} from Library/.starred-themes.json
        self.theme_stars_mtime = None
        self.load_all()

    # ------------------------------------------------------------------ misc
    @property
    def root(self) -> Path:
        return config.library_dir(self.settings)

    def note(self, msg: str):
        line = f"{datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        try:
            config.STATE_DIR.mkdir(parents=True, exist_ok=True)
            logf = config.STATE_DIR / f"service-{config.PLATFORM}.log"
            if logf.exists() and logf.stat().st_size > 2_000_000:
                logf.replace(logf.with_suffix(".old.log"))
            with open(logf, "a", encoding="utf-8") as f:
                f.write(f"{datetime.now():%Y-%m-%d} {line}\n")
        except OSError:
            pass
        self.log = (self.log + [line])[-200:]

    # ------------------------------------------------------- cross-machine lock
    @property
    def lock_path(self) -> Path:
        return self.root / LOCK_NAME

    def lock_info(self):
        try:
            with open(self.lock_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def writable(self) -> bool:
        info = self.lock_info()
        if not info or info.get("host") == config.HOSTNAME:
            return True
        age = time.time() - float(info.get("heartbeat", 0))
        return age > 60 * float(self.settings.get("lock_stale_minutes", 15))

    def heartbeat(self, force=False):
        """Claim/refresh the writer lock. Returns True if this machine is the writer."""
        if not force and not self.writable():
            return False
        info = self.lock_info() or {}
        stale_window = 60 * float(self.settings.get("lock_stale_minutes", 15))
        if (force or info.get("host") != config.HOSTNAME
                or time.time() - float(info.get("heartbeat", 0)) > stale_window / 3):
            tmp = self.lock_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"host": config.HOSTNAME, "platform": config.PLATFORM,
                           "heartbeat": time.time()}, f)
            tmp.replace(self.lock_path)
        return True

    def require_writable(self):
        if not self.writable():
            info = self.lock_info() or {}
            raise LibraryError(
                f"Read-only: {info.get('host')} is the writer. Take over in the extension's Tools page if that machine is off.")

    # ------------------------------------------------------------- scanning
    def discover(self):
        found = {}
        root = self.root
        for d in sorted(root.iterdir(), key=lambda p: p.name):
            if not d.is_dir() or d.name[0] in "._":
                continue
            bibs = sorted(p for p in d.iterdir() if p.suffix == ".bib" and p.is_file())
            if bibs:
                found[d.name] = (d, bibs[0])
        return found

    @staticmethod
    def signature(directory: Path) -> str:
        h = hashlib.md5()
        try:
            with os.scandir(directory) as it:
                items = sorted((e.name, e.stat().st_mtime_ns, e.stat().st_size)
                               for e in it if not e.name.startswith("."))
        except FileNotFoundError:
            return ""
        h.update(repr(items).encode())
        return h.hexdigest()

    # ----------------------------------------------------------- theme stars
    @property
    def theme_stars_path(self) -> Path:
        return self.root / ".starred-themes.json"

    def _load_theme_stars(self) -> bool:
        """Reload if the file changed (also when Box syncs it). Returns True if reloaded."""
        try:
            m = self.theme_stars_path.stat().st_mtime_ns
        except FileNotFoundError:
            m = None
        if m == self.theme_stars_mtime:
            return False
        self.theme_stars_mtime = m
        try:
            with open(self.theme_stars_path, "r", encoding="utf-8") as f:
                self.theme_stars = json.load(f) if m is not None else {}
        except (OSError, ValueError):
            self.theme_stars = {}
        return True

    def starred_themes(self, category: str) -> set:
        return set(self.theme_stars.get(category, []))

    def set_theme_star(self, category: str, theme: str, on: bool) -> list:
        self.require_writable()
        with self.lock:
            self._cat(category)
            themes = self.starred_themes(category)
            themes = themes | {theme} if on else themes - {theme}
            if themes:
                self.theme_stars[category] = sorted(themes)
            else:
                self.theme_stars.pop(category, None)
            tmp = self.theme_stars_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.theme_stars, f, indent=1, ensure_ascii=False, sort_keys=True)
            tmp.replace(self.theme_stars_path)
            self.theme_stars_mtime = self.theme_stars_path.stat().st_mtime_ns
            self.dirty.add(category)
            self.version += 1
            self.note(f"{'★' if on else '☆'} theme {category}/{theme}")
            return sorted(themes)

    def load_all(self):
        with self.lock:
            self._load_theme_stars()
            self.categories = {}
            for name, (d, bib) in self.discover().items():
                cat = Category(name, d, bib)
                self.categories[name] = cat
                self._load(cat)
            self.version += 1

    def _load(self, cat: Category, known_keys=None):
        """known_keys: keys present before this reload; entries not in it are new -> auto-starred."""
        with open(cat.bib_path, "r", encoding="utf-8") as f:
            text = f.read()
        cat.disk_text = text
        cat.lib = bibtexparser.parse_string(text.replace("&amp;", "&"))
        for b in cat.lib.failed_blocks:
            self.note(f"! {cat.name}: unparsable block near: {str(b.raw)[:80]!r}")
        changed = False
        for entry in cat.lib.entries:
            changed |= self._normalize(cat, entry)
            if known_keys is not None and entry.key not in known_keys and not is_starred(entry):
                set_field(entry, "star", "true")
                changed = True
                self.note(f"★ new entry {entry.key} (auto-starred)")
        new_text = bibtexparser.write_string(cat.lib)
        if (changed or new_text != text) and self.writable():
            self._write(cat, backup=True)
        cat.sig = self.signature(cat.dir)
        cat.mtime = time.time()

    def _normalize(self, cat: Category, entry: Entry) -> bool:
        """Absolute -> relative file paths; derive theme/zuozhe from the key."""
        changed = False
        files = split_files(field_str(entry, "file"))
        new_files = []
        for a, b, c in files:
            b2 = b.replace("\\:", ":")
            rel = None
            if b2.startswith("/") or (len(b2) > 1 and b2[1] == ":"):
                p = b2.replace("\\", "/")
                for base in (cat.dir, *self._platform_cat_dirs(cat.name)):
                    base = str(base).replace("\\", "/").rstrip("/") + "/"
                    if p.lower().startswith(base.lower()):
                        rel = p[len(base):]
                        break
                if rel is None:
                    self.note(f"! {entry.key}: file outside category folder: {b2}")
            new_files.append((a, rel if rel is not None else b, c))
        if files and new_files != files:
            set_field(entry, "file", join_files(new_files))
            changed = True
        author, _, theme, _ = BibUtils.analyse_citation_key(entry.key)
        theme = theme or "Temp"
        author = author or "N/A"
        if field_str(entry, "theme") != theme:
            set_field(entry, "theme", theme)
            changed = True
        if field_str(entry, "zuozhe") != author:
            set_field(entry, "zuozhe", author)
            changed = True
        return changed

    def _platform_cat_dirs(self, name):
        rel = self.root.relative_to(config.box_root(self.settings)) if self._under_box() else None
        out = []
        for plat, base in self.settings.get("box_root", {}).items():
            if rel is not None:
                out.append(pathlib.PurePath(base) / rel / name)
            # legacy layout (before the Library/ move)
            out.append(pathlib.PurePath(base) / "YefanBox/YefanBibliographies2" / name)
            out.append(pathlib.PurePath(base) / "YefanBox/YefanBibliographies2/Library" / name)
        return out

    def _under_box(self):
        try:
            self.root.relative_to(config.box_root(self.settings))
            return True
        except ValueError:
            return False

    def _write(self, cat: Category, backup=True):
        if backup and cat.bib_path.exists():
            bdir = config.STATE_DIR / "bib_backups" / cat.name
            bdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cat.bib_path, bdir / f"{datetime.now():%Y%m%d-%H%M%S}.bib")
            keep = int(self.settings.get("bib_backups_keep", 30))
            for old in sorted(bdir.glob("*.bib"))[:-keep]:
                old.unlink(missing_ok=True)
        text = bibtexparser.write_string(cat.lib)
        tmp = cat.bib_path.with_suffix(".bib.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, cat.bib_path)
        cat.disk_text = text
        cat.sig = self.signature(cat.dir)
        cat.mtime = time.time()
        self.version += 1
        self.dirty.add(cat.name)

    def poll(self) -> list:
        """Detect on-disk changes (JabRef, Finder, Box sync). Returns changed category names."""
        changed = []
        with self.lock:
            found = self.discover()
            known = self.all_keys()
            if self._load_theme_stars():  # edited on the other machine / by hand
                changed += list(found)
            for name in list(self.categories):
                if name not in found:
                    del self.categories[name]
                    changed.append(name)
            for name, (d, bib) in found.items():
                cat = self.categories.get(name)
                sig = self.signature(d)
                if cat is None:
                    cat = self.categories[name] = Category(name, d, bib)
                elif sig == cat.sig:
                    continue
                cat.bib_path = bib
                try:
                    self._load(cat, known_keys=known if self.writable() else None)
                except Exception as e:  # half-written file from Box/JabRef: retry next tick
                    self.note(f"! reload {name} failed: {e}")
                    continue
                changed.append(name)
            if changed:
                self.version += 1
        return changed

    # --------------------------------------------------------------- queries
    def entry_view(self, cat: Category, entry: Entry, full=False) -> dict:
        files = split_files(field_str(entry, "file"))
        paths = [b.replace("\\:", ":") for _, b, _ in files]
        pdf = next((p for p in paths if p.lower().endswith(".pdf")), None)
        images = [p for p in paths if p.lower().endswith(IMG_EXT)]
        author, year, theme, suffix = BibUtils.analyse_citation_key(entry.key)
        v = {
            "key": entry.key,
            "type": entry.entry_type,
            "category": cat.name,
            "theme": theme or "Temp",
            "title": display_text(field_str(entry, "title")) or "No Title",
            "author": display_text(field_str(entry, "author")),
            "year": field_str(entry, "year") or (year or ""),
            "doi": field_str(entry, "doi"),
            "venue": self._venue(entry),
            "star": is_starred(entry),
            "mine": author_matches(field_str(entry, "author"), self.settings.get("my_names", [])),
            "manual_complete": is_flag(entry, "complete"),
            "pending": is_flag(entry, "pending"),
            "notes": get_notes(entry),
            "misc": entry.entry_type.lower() == "misc",
            # @misc (websites, software, datasets...) is never "incomplete"
            "incomplete": (entry.entry_type.lower() != "misc" and not is_flag(entry, "complete")
                           and (not pdf or not images)),
            "pdf": pdf,
            "images": images,
            "image_ver": {p: self._mtime(cat.dir / p) for p in images},
            "files": paths,
        }
        if full:
            v["fields"] = {k: f.value for k, f in entry.fields_dict.items()}
            v["bibtex"] = self.entry_bibtex(entry)
        return v

    @staticmethod
    def entry_bibtex(entry: Entry) -> str:
        lib = bibtexparser.Library()
        lib.add(entry)
        return bibtexparser.write_string(lib).strip() + "\n"

    @staticmethod
    def _venue(entry: Entry) -> str:
        """One-line venue for a card: journal / conference short name, or what kind of work it is
        (Book, In: <book>, Inria Tech Report, ETH Zurich PhD Thesis...)."""
        t = entry.entry_type.lower()

        def get(*names, conference=None):
            for n in names:
                raw = field_str(entry, n)
                if raw and not re.search(r"\\url|https?://|www\.", raw):
                    v = short_venue(raw, conference)
                    if v:
                        return v
            return ""

        def kind(label, where):  # "Inria Tech Report"; a long name goes after, so the label survives the ellipsis
            if not where:
                return label
            return f"{where} {label}" if len(where) <= 22 else f"{label} · {where}"

        if t == "book":
            return "Book"
        if t in ("inbook", "incollection"):
            book = get("booktitle", conference=False)
            return f"In: {book}" if book else "Book Chapter"
        if t == "techreport":
            return kind("Tech Report", get("institution", "publisher", conference=False))
        if t == "phdthesis" or (t == "thesis" and re.search(r"(?i)ph\.?\s?d|doctor", field_str(entry, "type"))):
            return kind("PhD Thesis", get("school", "institution", conference=False))
        if t in ("mastersthesis", "masterthesis"):
            return kind("Master's Thesis", get("school", "institution", conference=False))
        if t == "thesis":
            return kind("Thesis", get("school", "institution", conference=False))
        if t.startswith("inproc") or t in ("conference", "proceedings"):
            v = get("booktitle", conference=True)
            if v:
                return v
        return get("journal", "journaltitle", "booktitle", "series", "howpublished")

    INTERNAL_FIELDS = {"file", "theme", "zuozhe", "star", "complete", "pending", "biji"}

    def citation_bibtex(self, key: str, latex=False) -> str:
        """Clean BibTeX for citing: BibGallery bookkeeping fields removed."""
        _, entry = self.find(key)
        fields = [Field(f.key, f.value) for f in entry.fields
                  if f.key.lower() not in self.INTERNAL_FIELDS]
        text = self.entry_bibtex(Entry(entry.entry_type, entry.key, fields))
        return BibUtils.utf8_to_latex_string(text).strip() + "\n" if latex else text

    def all_entries(self):
        for cat in self.categories.values():
            for e in cat.lib.entries:
                yield cat, e

    def find(self, key: str):
        for cat, e in self.all_entries():
            if e.key == key:
                return cat, e
        raise LibraryError(f"No entry with key {key!r}")

    def themes(self, category=None) -> list:
        counts = {}
        for cat, e in self.all_entries():
            if category and cat.name != category:
                continue
            t = BibUtils.analyse_citation_key(e.key)[2] or "Temp"
            counts[t] = counts.get(t, 0) + 1
        return sorted(counts.items(), key=lambda kv: kv[0].lower())  # alphabetical

    def categories_summary(self) -> list:
        out = []
        for name, cat in sorted(self.categories.items()):
            n = len(cat.lib.entries)
            out.append({"name": name, "entries": n})
        return out

    def search(self, q: str, limit=200) -> list:
        terms = [t for t in q.lower().split() if t]
        res = []
        for cat, e in self.all_entries():
            hay = " ".join([e.key, field_str(e, "title"), field_str(e, "author"),
                            field_str(e, "year"), field_str(e, "doi"), field_str(e, "theme"),
                            field_str(e, "biji"), cat.name]).lower()
            if all(t in hay for t in terms):
                res.append(self.entry_view(cat, e))
                if len(res) >= limit:
                    break
        return res

    def duplicates(self, doi="", title="", exclude_key=None) -> list:
        d, t = norm_doi(doi), norm_title(title)
        out = []
        for cat, e in self.all_entries():
            if e.key == exclude_key:
                continue
            if (d and norm_doi(field_str(e, "doi")) == d) or (
                    t and len(t) > 12 and norm_title(field_str(e, "title")) == t):
                out.append(self.entry_view(cat, e))
        return out

    def all_keys(self) -> set:
        return {e.key for _, e in self.all_entries()}

    def suggest_key(self, author: str, year: str, theme: str, exclude_key=None) -> str:
        author = ascii_letters(author)
        base = f"{author or 'Anon'}-{(year or '0000')[:4]}-{clean_theme(theme) or 'Temp'}"
        keys = self.all_keys() - {exclude_key}
        if base not in keys:
            return base
        n = 2
        while f"{base}-{n}" in keys:
            n += 1
        return f"{base}-{n}"

    # ---------------------------------------------------------------- writes
    def _cat(self, name) -> Category:
        if name not in self.categories:
            raise LibraryError(f"Unknown category {name!r}")
        return self.categories[name]

    def create_category(self, name: str) -> str:
        self.require_writable()
        name = clean_theme(name)
        if not name:
            raise LibraryError("Empty category name")
        with self.lock:
            if name in self.categories:
                return name
            if self.root == config.ROOT:
                raise LibraryError("Library/ folder missing; run the migration first")
            d = self.root / name
            d.mkdir(parents=True, exist_ok=True)
            bib = d / f"{name}.bib"
            if not bib.exists():
                bib.write_text(NEW_BIB_COMMENT, encoding="utf-8")
            cat = self.categories[name] = Category(name, d, bib)
            self._load(cat)
            self.version += 1
            self.note(f"+ category {name}")
            return name

    def _pdf_name(self, key, title, directory: Path):
        stem = f"{key} {safe_filename_title(title)}".strip()
        name = f"{stem}.pdf"
        n = 2
        while (directory / name).exists():
            name = f"{stem}{n}.pdf"
            n += 1
        return name

    def _next_image_name(self, cat: Category, entry: Entry, base_stem: str, ext: str):
        taken = {p.lower() for _, p, _ in split_files(field_str(entry, "file"))}
        existing = {p.name.lower() for p in cat.dir.iterdir()}
        n = 1
        while True:
            stem = base_stem if n == 1 else f"{base_stem}{n}"
            clash = any((stem + e).lower() in existing or (stem + e).lower() in taken for e in IMG_EXT)
            if not clash:
                return stem + ext
            n += 1

    def _append_file(self, entry: Entry, filename: str):
        files = split_files(field_str(entry, "file"))
        ext = os.path.splitext(filename)[1].lower()
        files.append(("", filename, FILE_TYPE.get(ext, ext.lstrip(".").upper())))
        set_field(entry, "file", join_files(files))

    def create_entry(self, category: str, entry_type: str, fields: dict, key: str,
                     pdf_tmp: str = None, force_duplicate=False) -> dict:
        self.require_writable()
        with self.lock:
            cat = self._cat(category)
            if not key or BibUtils.analyse_citation_key(key)[0] is None:
                raise LibraryError("Key must look like Author-Year-Theme")
            if key in self.all_keys():
                raise LibraryError(f"Key {key} already exists")
            if not force_duplicate:
                dups = self.duplicates(fields.get("doi", ""), fields.get("title", ""))
                if dups:
                    raise LibraryError("Duplicate of " + ", ".join(d["key"] for d in dups))
            entry = Entry(entry_type or "article", key, [])
            for k, v in fields.items():
                if v not in (None, "") and k not in ("file", "theme", "zuozhe"):
                    entry.set_field(Field(k, str(v)))
            if pdf_tmp:
                src = self._tmp_path(pdf_tmp)
                name = self._pdf_name(key, fields.get("title", ""), cat.dir)
                shutil.move(str(src), cat.dir / name)
                self._append_file(entry, name)
            set_field(entry, "star", "true")  # new entries start starred
            self._normalize(cat, entry)
            cat.lib.add(entry)
            self._write(cat)
            self.note(f"+ {key} -> {category}")
            return self.entry_view(cat, entry, full=True)

    def update_entry(self, key: str, bibtex: str, category: str = None) -> dict:
        """Replace an entry with edited BibTeX. A key or category change renames/moves its files."""
        self.require_writable()
        with self.lock:
            old_cat, old = self.find(key)
            parsed = bibtexparser.parse_string(bibtex)
            if parsed.failed_blocks or len(parsed.entries) != 1:
                raise LibraryError("BibTeX must contain exactly one valid entry")
            new = parsed.entries[0]
            new_cat = self._cat(category or old_cat.name)
            if BibUtils.analyse_citation_key(new.key)[0] is None:
                raise LibraryError("Key must look like Author-Year-Theme")
            if new.key != key and new.key in self.all_keys():
                raise LibraryError(f"Key {new.key} already exists")
            # rename / move files
            files = []
            for a, b, c in split_files(field_str(new, "file")):
                b2 = b.replace("\\:", ":")
                d, base = os.path.dirname(b2), os.path.basename(b2)
                # the edited file field may still use the old key, or already the new one
                old_name = new_name = base
                if new.key != key:
                    if base.startswith(key) and not base.startswith(new.key):
                        new_name = new.key + base[len(key):]
                    elif base.startswith(new.key) and not (old_cat.dir / b2).exists():
                        old_name = key + base[len(new.key):]
                src = old_cat.dir / os.path.join(d, old_name)
                nb = os.path.join(d, new_name)
                dst = new_cat.dir / nb
                if src != dst and src.exists():
                    if dst.exists():
                        raise LibraryError(f"Target file exists: {dst.name}")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), dst)
                files.append((a, nb if dst.exists() else b, c))
            if files:
                set_field(new, "file", join_files(files))
            self._normalize(new_cat, new)
            if new_cat is old_cat:
                old_cat.lib.replace(old, new, fail_on_duplicate_key=False)
                self._write(old_cat)
            else:
                old_cat.lib.remove(old)
                new_cat.lib.add(new)
                self._write(old_cat)
                self._write(new_cat)
            self.note(f"~ {key}" + (f" -> {new.key}" if new.key != key else "")
                      + (f" ({old_cat.name} -> {new_cat.name})" if new_cat is not old_cat else ""))
            return self.entry_view(new_cat, new, full=True)

    def delete_entry(self, key: str):
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            trash = self.root / TRASH_NAME / f"{datetime.now():%Y%m%d-%H%M%S}-{key}"
            trash.mkdir(parents=True, exist_ok=True)
            (trash / "entry.bib").write_text(self.entry_bibtex(entry), encoding="utf-8")
            (trash / "category.txt").write_text(cat.name, encoding="utf-8")
            for _, b, _ in split_files(field_str(entry, "file")):
                src = cat.dir / b.replace("\\:", ":")
                if src.exists():
                    shutil.move(str(src), trash / src.name)
            cat.lib.remove(entry)
            self._write(cat)
            self.note(f"- {key} (moved to {TRASH_NAME})")

    def attach_file(self, key: str, filename: str, data: bytes) -> dict:
        """PDF: becomes THE pdf of the entry (one per key) as '<key> <Title>.pdf'; a previous PDF goes
        to .trash and images named after it are renamed to the new stem. Images: next '<stem>N.ext'."""
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            ext = os.path.splitext(filename)[1].lower()
            title = field_str(entry, "title")
            if ext == ".pdf":
                return self._replace_pdf(cat, entry, data)
            if ext in IMG_EXT:
                name = self._next_image_name(cat, entry, self._image_stem(entry, title), ext)
            else:
                name = f"{key} {os.path.basename(filename)}"
            (cat.dir / name).write_bytes(data)
            self._append_file(entry, name)
            self._write(cat)
            self.note(f"+ file {name}")
            return self.entry_view(cat, entry, full=True)

    def _replace_pdf(self, cat: Category, entry: Entry, data: bytes) -> dict:
        key, title = entry.key, field_str(entry, "title")
        files = split_files(field_str(entry, "file"))
        old_pdfs = [b.replace("\\:", ":") for _, b, _ in files if b.lower().endswith(".pdf")]
        old_stem = os.path.splitext(old_pdfs[0])[0] if old_pdfs else None
        # retire the old PDF(s)
        trash = None
        for old in old_pdfs:
            src = cat.dir / old
            if src.exists():
                trash = trash or self._trash_dir(f"{key}-old-pdf")
                shutil.move(str(src), trash / src.name)
        name = self._pdf_name(key, title, cat.dir)
        (cat.dir / name).write_bytes(data)
        new_stem = os.path.splitext(name)[0]
        out, placed = [], False
        for a, b, c in files:
            n = b.replace("\\:", ":")
            if n.lower().endswith(".pdf"):
                if not placed:
                    out.append(("", name, "PDF"))
                    placed = True
                continue
            if old_stem and new_stem != old_stem and n.startswith(old_stem) and n.lower().endswith(IMG_EXT):
                n2 = new_stem + n[len(old_stem):]
                if (cat.dir / n).exists() and not (cat.dir / n2).exists():
                    os.replace(cat.dir / n, cat.dir / n2)
                    out.append((a, n2, c))
                    continue
            out.append((a, b, c))
        if not placed:
            out.insert(0, ("", name, "PDF"))
        set_field(entry, "file", join_files(out))
        self._write(cat)
        self.note(f"+ pdf {name}" + (f" (replaced {len(old_pdfs)} old)" if old_pdfs else ""))
        return self.entry_view(cat, entry, full=True)

    def _trash_dir(self, label: str) -> Path:
        d = self.root / TRASH_NAME / f"{datetime.now():%Y%m%d-%H%M%S}-{label}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _image_stem(self, entry: Entry, title: str):
        for _, b, _ in split_files(field_str(entry, "file")):
            if b.lower().endswith(".pdf"):
                return os.path.splitext(b.replace("\\:", ":"))[0]
        return f"{entry.key} {safe_filename_title(title)}".strip()

    def add_snapshot(self, pdf_rel: str, data: bytes, ext=".jpg") -> dict:
        """pdf_rel = '<Category>/<file>.pdf'. Saves '<pdf stem>N<ext>' next to the PDF."""
        self.require_writable()
        ext = ext if ext.startswith(".") else "." + ext
        with self.lock:
            category, _, fname = pdf_rel.partition("/")
            cat = self._cat(category)
            entry = None
            for e in cat.lib.entries:
                if any(b.replace("\\:", ":") == fname for _, b, _ in split_files(field_str(e, "file"))):
                    entry = e
                    break
            if entry is None:
                raise LibraryError(f"No entry in {category} links {fname}")
            stem = os.path.splitext(fname)[0]
            name = self._next_image_name(cat, entry, stem, ext)
            (cat.dir / name).write_bytes(data)
            self._append_file(entry, name)
            self._write(cat)
            self.note(f"+ snapshot {name}")
            return {"file": name, "entry": self.entry_view(cat, entry)}

    def remove_file(self, key: str, filename: str):
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            files = [f for f in split_files(field_str(entry, "file")) if f[1].replace("\\:", ":") != filename]
            set_field(entry, "file", join_files(files))
            src = cat.dir / filename
            if src.exists():
                trash = self.root / TRASH_NAME / f"{datetime.now():%Y%m%d-%H%M%S}-{key}-file"
                trash.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), trash / src.name)
            self._write(cat)

    @staticmethod
    def _mtime(path) -> int:
        try:
            return int(os.stat(path).st_mtime)
        except OSError:
            return 0

    def replace_image(self, key: str, filename: str, data: bytes) -> dict:
        """Overwrite one of an entry's images in place (edited in the browser). The previous
        version goes to Library/.trash so a bad edit can be recovered."""
        self.require_writable()
        if not data:
            raise LibraryError("Empty image")
        with self.lock:
            cat, entry = self.find(key)
            names = [b.replace("\\:", ":") for _, b, _ in split_files(field_str(entry, "file"))]
            norm = lambda n: unicodedata.normalize("NFC", n)
            match = next((n for n in names if norm(n) == norm(filename)), None)
            if not match or not match.lower().endswith(IMG_EXT) or "/" in match or "\\" in match:
                raise LibraryError(f"{filename} is not an image of {key}")
            path = cat.dir / match
            if path.exists():
                trash = self.root / TRASH_NAME / f"{datetime.now():%Y%m%d-%H%M%S}-{key}-edited"
                trash.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, trash / path.name)
            tmp = path.with_name(f".edit-{uuid.uuid4().hex[:8]}{path.suffix}")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            self.note(f"edited image {match}")
            return self.entry_view(cat, entry)

    def reorder_files(self, key: str, order: list) -> dict:
        """Reorder an entry's images by rewriting the order they are listed in its `file` field
        (the gallery shows them in that order). Files are not renamed; non-image files keep their slots."""
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            files = split_files(field_str(entry, "file"))
            names = [b.replace("\\:", ":") for _, b, _ in files]
            img_slots = [i for i, n in enumerate(names) if n.lower().endswith(IMG_EXT)]
            norm = lambda n: unicodedata.normalize("NFC", n)
            rank = {norm(n): i for i, n in enumerate(order)}
            new_order = sorted(img_slots, key=lambda i: (rank.get(norm(names[i]), len(rank)), i))
            if new_order == img_slots:
                return self.entry_view(cat, entry)
            out = list(files)
            for slot, src in zip(img_slots, new_order):
                out[slot] = files[src]
            set_field(entry, "file", join_files(out))
            self._write(cat)
            self.note(f"reordered {len(img_slots)} images of {key}")
            return self.entry_view(cat, entry)

    def set_note(self, key: str, index, text) -> dict:
        """Add (index None), replace (text) or delete (text None) one note in the `biji` field."""
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            notes = get_notes(entry)
            if index is None:
                t = clean_note(text)
                if not t:
                    raise LibraryError("The note is empty")
                notes.append(t)
                what = "added"
            else:
                i = int(index)
                if not 0 <= i < len(notes):
                    raise LibraryError("That note no longer exists (the page may be out of date)")
                if text is None:
                    notes.pop(i)
                    what = "deleted"
                else:
                    t = clean_note(text)
                    if not t:
                        raise LibraryError("The note is empty (use delete to remove it)")
                    notes[i] = t
                    what = "edited"
            if notes:
                set_field(entry, "biji", NOTE_SEP.join(notes))
            elif "biji" in entry.fields_dict:
                entry.pop("biji")
            self._write(cat)
            self.note(f"note {what} on {key}")
            return self.entry_view(cat, entry)

    def reveal_pdf(self, key: str) -> dict:
        """Show the entry's PDF selected in Finder (mac) / Explorer (win). Works on any machine
        (not only the writer): it only opens a window on this computer."""
        import subprocess
        with self.lock:
            cat, entry = self.find(key)
            v = self.entry_view(cat, entry)
            if not v["pdf"]:
                raise LibraryError(f"{key} has no PDF")
            path = (cat.dir / v["pdf"]).resolve()
        if not path.is_file():
            raise LibraryError(f"{v['pdf']} is missing from the folder")
        if config.PLATFORM == "mac":
            subprocess.Popen(["open", "-R", str(path)])
        elif config.PLATFORM == "win":
            subprocess.Popen(["explorer", "/select,", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path.parent)])
        return {"ok": True, "path": str(path)}

    def set_flag(self, key: str, name: str, on: bool) -> dict:
        """Boolean bib field (star / complete): present as {true} or absent."""
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            if on:
                set_field(entry, name, "true")
            elif name in entry.fields_dict:
                entry.pop(name)
            self._write(cat)
            self.note(f"{name}={'on' if on else 'off'} {key}")
            return self.entry_view(cat, entry)

    def set_star(self, key: str, on: bool) -> dict:
        return self.set_flag(key, "star", on)

    # --------------------------------------------------------------- uploads
    def save_tmp(self, data: bytes) -> str:
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        for old in TMP_DIR.iterdir():  # clean uploads older than a day
            if time.time() - old.stat().st_mtime > 86400:
                old.unlink(missing_ok=True)
        tid = uuid.uuid4().hex
        (TMP_DIR / tid).write_bytes(data)
        return tid

    def _tmp_path(self, tid: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", tid or ""):
            raise LibraryError("bad upload id")
        p = TMP_DIR / tid
        if not p.exists():
            raise LibraryError("upload expired; save again")
        return p

    # ---------------------------------------------------------------- health
    def health(self) -> dict:
        report = {"multiple_pdfs": [], "no_pdf": [], "missing_files": [], "unlinked_files": [], "bad_keys": [],
                  "odd_chars": [], "duplicate_keys": []}
        seen = {}
        odd = re.compile("[✅ ​﻿ ]")
        with self.lock:
            for cat in self.categories.values():
                linked = set()
                for e in cat.lib.entries:
                    v = self.entry_view(cat, e)
                    if e.key in seen:
                        report["duplicate_keys"].append({"key": e.key, "categories": [seen[e.key], cat.name]})
                    seen[e.key] = cat.name
                    if BibUtils.analyse_citation_key(e.key)[0] is None:
                        report["bad_keys"].append({"key": e.key, "category": cat.name})
                    if not v["pdf"]:
                        report["no_pdf"].append({"key": e.key, "category": cat.name})
                    pdfs = [f for f in v["files"] if f.lower().endswith(".pdf")]
                    if len(pdfs) > 1:
                        report["multiple_pdfs"].append({"key": e.key, "category": cat.name, "files": pdfs})
                    for p in v["files"]:
                        linked.add(unicodedata.normalize("NFC", p))
                        if not (cat.dir / p).exists():
                            report["missing_files"].append({"key": e.key, "category": cat.name, "file": p})
                    for k, f in e.fields_dict.items():
                        if isinstance(f.value, str) and odd.search(f.value):
                            report["odd_chars"].append({"key": e.key, "category": cat.name, "field": k})
                keys = sorted((e.key for e in cat.lib.entries), key=len, reverse=True)
                for p in sorted(cat.dir.iterdir()):
                    if p.is_file() and p.suffix != ".bib" and not p.name.startswith(".") and unicodedata.normalize("NFC", p.name) not in linked:
                        nm = unicodedata.normalize("NFC", p.name)
                        owner = next((k for k in keys if nm.startswith(unicodedata.normalize("NFC", k) + " ")
                                      or nm.startswith(unicodedata.normalize("NFC", k) + ".")), None)
                        report["unlinked_files"].append({"category": cat.name, "file": nm, "key": owner})
        return report

    def link_unlinked(self) -> int:
        """Register files named '<key> ...' that sit in a category folder but are not in the bib."""
        self.require_writable()
        n = 0
        touched = set()
        with self.lock:
            for item in self.health()["unlinked_files"]:
                if not item["key"]:
                    continue
                cat = self.categories[item["category"]]
                entry = next(e for e in cat.lib.entries if e.key == item["key"])
                self._append_file(entry, item["file"])
                n += 1
                touched.add(cat.name)
            for name in touched:
                self._write(self.categories[name])
        self.note(f"linked {n} files")
        return n


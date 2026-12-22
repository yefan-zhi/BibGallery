"""In-memory index of the library + every write operation on it.

Layout:   <library_dir>/<Category>/<Category>.bib  + PDFs + images
Keys:     Author-Year-Theme[-n]
Files:    "<key> <Title>.pdf", images "<key> <Title> 1.jpg", "... 2.jpg", "... 3.jpg"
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
from .cn_names import has_han
from .util import (
    IMG_EXT,
    author_matches,
    BibUtils,
    QuickUtils,
    ascii_letters,
    clean_doi,
    clean_theme,
    conference_alias,
    first_author_lastname,
    key_author,
    norm_doi,
    short_venue,
    venue_acronyms,
    norm_title,
    safe_filename_title,
    strip_latex,
    to_jpeg,
)

TMP_DIR = Path(tempfile.gettempdir()) / "bibgallery_uploads"
TRASH_NAME = ".trash"
LOCK_NAME = ".bibgallery.lock"
KEEP_NAME = ".cleanup-keep.json"  # folder clean-up: paths the user chose to keep as they are
NEW_BIB_COMMENT = "@comment{jabref-meta: databaseType:bibtex;}\n"
FILE_TYPE = {".pdf": "PDF", ".jpg": "JPG image", ".jpeg": "JPG image", ".png": "PNG image",
             ".gif": "GIF image", ".bmp": "BMP image", ".webp": "WEBP image"}


class LibraryError(Exception):
    pass


def _file_unesc(s: str) -> str:
    return s.replace("\\;", ";").replace("\\:", ":")


def _file_esc(s: str) -> str:
    return s.replace(";", "\\;").replace(":", "\\:")


def split_files(value: str):
    """JabRef file field -> [(desc, path, type)]. ';' between files and ':' between the parts are separators;
    inside a name they are escaped (\\; \\:), e.g. a title "A; B" in the file name."""
    out = []
    if not value:
        return out
    for part in re.split(r"(?<!\\);", value):
        if not part.strip():
            continue
        parts = re.split(r"(?<!\\):", part, maxsplit=2)
        if len(parts) != 3:
            parts = (["", part, ""] + [""])[:3]
        out.append(tuple(_file_unesc(p) for p in parts))
    return out


def join_files(files) -> str:
    return ";".join(f"{_file_esc(a)}:{_file_esc(b)}:{_file_esc(c)}" for a, b, c in files)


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


LAYOUT_FIELD = "shunxu"  # retired: notes and images used to interleave; the field is dropped on load
RETIRED_FIELDS = {LAYOUT_FIELD, "theme", "zuozhe"}  # dropped on load: theme / author come from the key (JabRef used them)


def _images_of(entry: Entry) -> list:
    return [b.replace("\\:", ":") for _, b, _ in split_files(field_str(entry, "file"))
            if b.lower().endswith(IMG_EXT)]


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
        self._views, self._views_settings = {}, None  # entry_view's cache: (category, key) -> (fields, cat.sig, view)
        self.category_stars = set()  # from Library/.starred-categories.json: shown first on the landing / All Entries pages
        self.category_stars_mtime = None
        self.load_all()

    # ------------------------------------------------------------------ misc
    @property
    def root(self) -> Path:
        return config.library_dir(self.settings)

    @property
    def auto_star(self) -> bool:
        """Setting auto_star_new: new entries start starred."""
        return bool(self.settings.get("auto_star_new", config.DEFAULTS["auto_star_new"]))

    def note(self, msg: str):
        line = f"{datetime.now():%H:%M:%S} {msg}"
        try:
            print(line, flush=True)
        except (OSError, ValueError):  # e.g. a legacy Windows code page without "→": the log file still gets it
            pass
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

    @property
    def category_stars_path(self) -> Path:
        return self.root / ".starred-categories.json"

    def _load_category_stars(self) -> bool:
        """Reload if the file changed (also when Box syncs it). Returns True if reloaded."""
        try:
            m = self.category_stars_path.stat().st_mtime_ns
        except FileNotFoundError:
            m = None
        if m == self.category_stars_mtime:
            return False
        self.category_stars_mtime = m
        try:
            with open(self.category_stars_path, "r", encoding="utf-8") as f:
                self.category_stars = set(json.load(f)) if m is not None else set()
        except (OSError, ValueError, TypeError):
            self.category_stars = set()
        return True

    def _save_category_stars(self):
        tmp = self.category_stars_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(sorted(self.category_stars), f, indent=1, ensure_ascii=False)
        tmp.replace(self.category_stars_path)
        self.category_stars_mtime = self.category_stars_path.stat().st_mtime_ns

    def starred_categories(self) -> set:
        return {c for c in self.category_stars if c in self.categories}

    def set_category_star(self, category: str, on: bool) -> list:
        self.require_writable()
        with self.lock:
            self._cat(category)
            self.category_stars = self.category_stars | {category} if on else self.category_stars - {category}
            self._save_category_stars()
            self.dirty.add(category)  # the landing / All Entries pages are drawn again
            self.version += 1
            self.note(f"{'★' if on else '☆'} category {category}")
            return sorted(self.starred_categories())

    def _rename_category_star(self, old: str, new: str = None):
        """A category renamed (new), merged into another (new: keeps its star if either had one) or removed."""
        if old in self.category_stars:
            self.category_stars = (self.category_stars - {old}) | ({new} if new else set())
            self._save_category_stars()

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
            self._load_category_stars()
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
            if known_keys is not None and entry.key not in known_keys and not is_starred(entry) and self.auto_star:
                set_field(entry, "star", "true")
                changed = True
                self.note(f"★ new entry {entry.key} (auto-starred)")
        new_text = bibtexparser.write_string(cat.lib)
        if (changed or new_text != text) and self.writable():
            self._write(cat, backup=True)
        cat.sig = self.signature(cat.dir)
        cat.mtime = time.time()

    def _normalize(self, cat: Category, entry: Entry) -> bool:
        """Drop retired fields. Author and theme come from the key alone (Author-Year-Theme); file paths
        are checked in the clean-up, not rewritten here."""
        changed = False
        for k in [k for k in entry.fields_dict if k.lower() in RETIRED_FIELDS]:
            entry.pop(k)
            changed = True
        return changed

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
            if self._load_theme_stars() | self._load_category_stars():  # edited on the other machine / by hand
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
        """What the pages show of an entry. Cached: kept while the entry's fields, its category folder
        (cat.sig: names, sizes, times of its files) and the settings stay the same."""
        if self._views_settings is not self.settings:  # settings saved: my names, completeness ...
            self._views, self._views_settings = {}, self.settings
        fp = (entry.entry_type, tuple((f.key, f.value) for f in entry.fields))
        hit = self._views.get((cat.name, entry.key))
        if hit and hit[0] == fp and hit[1] == cat.sig:
            v = dict(hit[2])
        else:
            v = self._entry_view(cat, entry)
            self._views[(cat.name, entry.key)] = (fp, cat.sig, v)
            v = dict(v)
        if full:
            v["fields"] = {k: f.value for k, f in entry.fields_dict.items()}
            v["bibtex"] = self.entry_bibtex(entry)
        return v

    def _entry_view(self, cat: Category, entry: Entry) -> dict:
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
            "venue_q": self._venue_q(entry),
            "star": is_starred(entry),
            "mine": author_matches(field_str(entry, "author"), self.settings.get("my_names", [])),
            "manual_complete": is_flag(entry, "complete"),
            "pending": is_flag(entry, "pending"),
            "notes": get_notes(entry),
            "abstract": self._abstract(entry),  # searched too (N/A: none)
            # attachments: notes (in `biji` order) always before images (in `file` order)
            "layout": "N" * len(get_notes(entry)) + "I" * len(_images_of(entry)),
            "misc": entry.entry_type.lower() == "misc",
            # complete: a PDF and at least one screenshot or note. Only the types checked in Settings →
            # Completeness (by default not @book, @misc, other types) can be incomplete; also marked by hand
            "checked": config.checks_complete(self.settings, entry.entry_type),
            "incomplete": (config.checks_complete(self.settings, entry.entry_type) and not is_flag(entry, "complete")
                           and (not pdf or not (images or get_notes(entry)))),
            "pdf": pdf,
            "renames": self.expected_renames(entry),  # files not named '<key> <Title>.pdf' / '… N.jpg'
            "images": images,
            "image_ver": {p: self._mtime(cat.dir / p) for p in images},
            "files": paths,
        }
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
            raw = field_str(entry, "booktitle")
            conf = conference_alias(display_text(raw)) if raw else ""
            if conf:  # a chapter in a conference book (Fabricate 2020) reads as that conference
                return conf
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

    VENUE_FIELDS = ("journal", "journaltitle", "shortjournal", "booktitle", "series", "eventtitle", "howpublished")

    @classmethod
    def _venue_q(cls, entry: Entry) -> str:
        """Venue words for search: every venue field as written, its short name (ACM TOG, ICRA...) and
        initial-letter acronyms (CAD, CMAME, ICRA), so a venue is found by its abbreviation."""
        terms = []
        for n in cls.VENUE_FIELDS:
            raw = field_str(entry, n)
            if raw and not re.search(r"\\url|https?://|www\.", raw):
                raw = display_text(raw)
                terms += [raw, short_venue(raw), conference_alias(raw), *sorted(venue_acronyms(raw))]
        return " ".join(dict.fromkeys(t for t in terms if t)).lower()

    INTERNAL_FIELDS = {"file", "star", "complete", "pending", "biji", LAYOUT_FIELD}

    def citation_bibtex(self, key: str, latex=False) -> str:
        """Clean BibTeX for citing: BibGallery bookkeeping fields removed."""
        _, entry = self.find(key)
        fields = [Field(f.key, f.value) for f in entry.fields
                  if f.key.lower() not in self.INTERNAL_FIELDS]
        text = self.entry_bibtex(Entry(entry.entry_type, entry.key, fields))
        return BibUtils.utf8_to_latex_string(text).strip() + "\n" if latex else text

    def _abstract(self, e: Entry) -> str:
        a = field_str(e, "abstract").strip()
        return "" if a == self.NO_ABSTRACT else a

    def stats(self) -> dict:
        """The landing page's overview: counts over the whole library."""
        out = {"entries": 0, "pdf": 0, "abstract": 0, "abstract_na": 0, "notes": 0, "images": 0, "annotated": 0,
               "starred": 0, "pending": 0, "incomplete": 0, "mine": 0, "types": {}, "years": [],
               "categories": len(self.categories), "starred_categories": len(self.starred_categories()), "themes": 0}
        with self.lock:
            themes = set()
            for cat, e in self.all_entries():
                v = self.entry_view(cat, e)
                out["entries"] += 1
                themes.add((cat.name, v["theme"]))
                out["pdf"] += bool(v["pdf"])
                a = field_str(e, "abstract").strip()
                out["abstract"] += bool(a) and a != self.NO_ABSTRACT
                out["abstract_na"] += a == self.NO_ABSTRACT
                out["notes"] += len(v["notes"])
                out["images"] += len(v["images"])
                out["annotated"] += bool(v["notes"] or v["images"])
                for k in ("star", "pending", "incomplete", "mine"):
                    out["starred" if k == "star" else k] += bool(v[k])
                t = config.type_group(e.entry_type)
                out["types"][t] = out["types"].get(t, 0) + 1
                y = re.match(r"\d{4}", v["year"] or "")
                if y:
                    out["years"].append(int(y.group(0)))
            out["themes"] = len(themes)
        return out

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
        """Every category by name, with its entry count and whether it is starred."""
        out = []
        stars = self.starred_categories()
        for name, cat in sorted(self.categories.items()):
            n = len(cat.lib.entries)
            out.append({"name": name, "entries": n, "star": name in stars})
        return out

    def search(self, q: str, limit=200) -> list:
        terms = [t for t in q.lower().split() if t]
        res = []
        for cat, e in self.all_entries():
            hay = " ".join([e.key, field_str(e, "title"), field_str(e, "author"),
                            field_str(e, "year"), field_str(e, "doi"),
                            field_str(e, "biji"), self._abstract(e), cat.name, self._venue(e), self._venue_q(e),
                            e.entry_type, "@" + e.entry_type]).lower()  # the type too: "article", "@misc"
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
        author = key_author(author, keep_caps=True)  # typed by hand: keep what the user capitalised
        base = f"{author or 'Anon'}-{(year or '0000')[:4]}-{clean_theme(theme) or 'Temp'}"
        keys = {k.casefold() for k in self.all_keys() if k != exclude_key}  # keys are unique ignoring case
        if base.casefold() not in keys:
            return base
        n = 2
        while f"{base}-{n}".casefold() in keys:
            n += 1
        return f"{base}-{n}"

    def key_from_name(self, name: str):
        """'Author-2020-Theme[-n] Title.pdf' (a file named the BibGallery way) -> its key parts, the key
        to use (that exact key if it is free and well-formed, else the next free one), whether the key
        is taken, and the category where that key / theme lives."""
        token = re.split(r"\s", os.path.basename(name.replace("\\", "/")).strip(), maxsplit=1)[0]
        token = unicodedata.normalize("NFC", re.sub(r"\.pdf$", "", token, flags=re.I))
        author, year, theme, suffix = BibUtils.analyse_citation_key(token)
        if not author or not theme or not (author[0].isupper() or has_han(author[0])) or not re.fullmatch(r"[^\W\d_][\w'’-]*", author):
            return None
        with self.lock:
            low = token.casefold()  # the disk ignores case, so "…-Manipulation" is "…-manipulation"
            taken = next(((cat, e) for cat, e in self.all_entries()
                          if unicodedata.normalize("NFC", e.key).casefold() == low), None)
            nxt = self.suggest_key(author, year, theme)
            plain = f"{key_author(author, keep_caps=True)}-{year}-{clean_theme(theme)}"
            use = token if not taken and plain + suffix == token else nxt
            counts = {}
            for cat, e in self.all_entries():
                if (BibUtils.analyse_citation_key(e.key)[2] or "").lower() == theme.lower():
                    counts[cat.name] = counts.get(cat.name, 0) + 1
            category = taken[0].name if taken else (max(counts, key=counts.get) if counts else None)
            out = {"token": token, "author": author, "year": year, "theme": theme, "suffix": suffix,
                   "key": use, "category": category, "taken": None}
            if taken:
                v = self.entry_view(*taken)
                out["taken"] = {k: v[k] for k in ("key", "category", "title", "pdf", "theme")}
            return out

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

    def _save_theme_stars(self):
        tmp = self.theme_stars_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.theme_stars, f, indent=1, ensure_ascii=False, sort_keys=True)
        tmp.replace(self.theme_stars_path)
        self.theme_stars_mtime = self.theme_stars_path.stat().st_mtime_ns

    @staticmethod
    def _move(src: Path, dst: Path):
        """Rename, also when only the letter case changes (case-insensitive disks)."""
        if src == dst:
            return
        if dst.exists() and not _same_file(src, dst):
            raise LibraryError(f"Target exists: {dst.name}")
        if dst.exists():  # same file, other case: step aside first
            tmp = src.with_name(f".rename-{uuid.uuid4().hex[:8]}")
            os.replace(src, tmp)
            src = tmp
        os.replace(src, dst)

    def _move_kept(self, old: str, new: str):
        """Clean-up 'keep' paths under Library/<old>/ follow the category to <new>/."""
        kept = self.kept()
        moved = [new + k[len(old):] if k == old or k.startswith(old + "/") else k for k in kept]
        if moved != kept:
            tmp = self.keep_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(sorted(set(moved)), ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.keep_path)

    def rename_category(self, old: str, new: str, merge=False) -> dict:
        """Folder Library/<old>/ -> <new>/ and its bib <old>.bib -> <new>.bib. Keys and file
        names stay; starred themes and clean-up 'keep' paths follow.
        When <new> is already a category: {"exists": <its name>, "count": its entries} unless merge,
        which moves every entry and file of <old> into it (see merge_category).
        Returns {"name": the category's name now}."""
        self.require_writable()
        new = clean_theme(new)
        if not new:
            raise LibraryError("Empty category name")
        with self.lock:
            cat = self._cat(old)
            if new == old:
                return {"name": new}
            other = next((n for n in self.categories if n != old and n.lower() == new.lower()), None)
            if other:
                if not merge:
                    return {"exists": other, "count": len(self.categories[other].lib.entries)}
                return self.merge_category(old, other)
            d = self.root / new
            if d.exists() and not _same_file(d, cat.dir):
                raise LibraryError(f"A folder named {new} already exists in the library")
            self._move(cat.dir, d)
            bib = d / f"{new}.bib"
            old_bib = d / cat.bib_path.name
            if old_bib.exists():
                self._move(old_bib, bib)
            else:
                bib = next(p for p in sorted(d.iterdir()) if p.suffix == ".bib")
            del self.categories[old]
            cat.name, cat.dir, cat.bib_path = new, d, bib
            self.categories = dict(sorted({**self.categories, new: cat}.items()))
            cat.sig = self.signature(d)
            if old in self.theme_stars:
                self.theme_stars[new] = self.theme_stars.pop(old)
                self._save_theme_stars()
            self._rename_category_star(old, new)
            self._move_kept(old, new)
            self.dirty |= {old, new}
            self.version += 1
            self.note(f"~ category {old} -> {new}")
            return {"name": new}

    def merge_category(self, old: str, into: str) -> dict:
        """Every entry of <old> goes to <into> (keys stay, so citations keep working), every file of its
        folder (sub-folders kept) moves along, starred themes and 'keep' paths follow; the emptied
        category then goes to the trash like any empty one. Nothing moves when a file name is taken."""
        self.require_writable()
        with self.lock:
            src, dst = self._cat(old), self._cat(into)
            if src is dst:
                return {"name": into}
            bib = src.bib_path.resolve()
            files = [p for p in src.dir.rglob("*") if p.is_file() and p.resolve() != bib
                     and not any(part.startswith(".") for part in p.relative_to(src.dir).parts)
                     and not p.name.endswith(".bib.tmp")]
            clash = [p.relative_to(src.dir).as_posix() for p in files if (dst.dir / p.relative_to(src.dir)).exists()]
            if clash:
                raise LibraryError(f"Cannot merge: {into} already has " + ", ".join(clash[:5])
                                   + (f" and {len(clash) - 5} more" if len(clash) > 5 else ""))
            for p in files:
                t = dst.dir / p.relative_to(src.dir)
                t.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), t)
            entries = list(src.lib.entries)
            for e in entries:
                src.lib.remove(e)
                dst.lib.add(e)
            self._write(dst)
            self._write(src)
            if old in self.theme_stars:
                self.theme_stars[into] = sorted(set(self.theme_stars.get(into, [])) | set(self.theme_stars.pop(old)))
                self._save_theme_stars()
            self._rename_category_star(old, into)
            self._move_kept(old, into)
            self.note(f"~ category {old} merged into {into} ({len(entries)} entries, {len(files)} files)")
            if self._is_empty(src):
                self._remove_category(src, f"merged into {into}")
            return {"name": into, "merged": len(entries)}

    KEEP_WHEN_EMPTY = {"temp"}  # the inbox: often empty, never removed on its own

    def _is_empty(self, cat: Category) -> bool:
        """Empty = no entries in the bib and no file in the folder but the bib (hidden files,
        such as .DS_Store, do not count)."""
        if cat.lib.entries:
            return False
        bib = cat.bib_path.resolve()
        for p in cat.dir.rglob("*"):
            rel = p.relative_to(cat.dir).parts
            if p.is_file() and not any(part.startswith(".") for part in rel) and p.resolve() != bib \
                    and not p.name.endswith(".bib.tmp"):
                return False
        return True

    def empty_categories(self) -> list:
        with self.lock:
            return [c for c in self.categories.values()
                    if c.name.lower() not in self.KEEP_WHEN_EMPTY and self._is_empty(c)]

    def _remove_category(self, cat: Category, why: str):
        """The folder (bib and hidden leftovers) moves to .trash/<time>-category-<name>/, so it
        can be restored."""
        trash = self._trash_dir(f"category-{cat.name}")
        shutil.move(str(cat.dir), trash / cat.dir.name)
        del self.categories[cat.name]
        if self.theme_stars.pop(cat.name, None) is not None:
            self._save_theme_stars()
        self._rename_category_star(cat.name)
        self.dirty.add(cat.name)
        self.version += 1
        self.note(f"- category {cat.name} ({why}; folder moved to {TRASH_NAME})")

    def _drop_if_empty(self, cat: Category):
        """A category left empty by deleting or moving its last entry goes too (Temp stays)."""
        if cat.name in self.categories and cat.name.lower() not in self.KEEP_WHEN_EMPTY and self._is_empty(cat):
            self._remove_category(cat, "empty")

    def delete_empty_category(self, name: str) -> dict:
        """Clean-up: remove an empty category. Refused when it has entries or files."""
        self.require_writable()
        with self.lock:
            cat = self._cat(name)
            if not self._is_empty(cat):
                raise LibraryError(f"{name} is not empty: it has entries or files besides {cat.bib_path.name}")
            self._remove_category(cat, "empty, removed in clean-up")
            return {"ok": True}

    def _bad_path_source(self, cat: Category, p: str):
        """Where a linked file with a bad path actually is: the path itself, else a file of that
        name already in the category folder; None when neither exists."""
        src = Path(p.replace("\\", "/")) if is_absolute_path(p) else cat.dir / p.replace("\\", "/")
        if src.is_file():
            return src
        flat = cat.dir / _plain(p)
        return flat if flat.is_file() else None

    def flatten_path(self, key: str, file: str) -> dict:
        """Clean-up: a linked file must be a plain name in its category folder. Moves the file
        there (from a subfolder or from anywhere on disk) and links it by its name alone."""
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            files = split_files(field_str(entry, "file"))
            same = lambda b: b.replace("\\:", ":") == file
            if not any(same(b) for _, b, _ in files):
                raise LibraryError(f"{key} does not link {file}")
            src = self._bad_path_source(cat, file)
            if src is None:
                raise LibraryError(f"{file} is not on disk: unlink it, or choose the file again")
            name = _plain(file)
            dst = cat.dir / name
            if dst.exists() and not _same_file(src, dst):
                raise LibraryError(f"A different file named {name} is already in {cat.name}")
            if not _same_file(src, dst):
                old_dir = src.parent
                shutil.move(str(src), dst)
                while old_dir != cat.dir and _inside(old_dir, cat.dir) and not any(old_dir.iterdir()):
                    old_dir.rmdir()  # a subfolder of the category left empty
                    old_dir = old_dir.parent
            set_field(entry, "file", join_files([(a, name if same(b) else b, c) for a, b, c in files]))
            self._write(cat)
            self.note(f"~ {key}: {file} -> {name}")
            return self.entry_view(cat, entry, full=True)

    def _rekey(self, cat: Category, e: Entry, key: str, moves: list):
        """Give entry `e` the key `key`: files named after the old key are renamed with it
        (each (new, old) path is appended to `moves`, so a failed batch can put them back)."""
        files = []
        for a, b, c in split_files(field_str(e, "file")):
            n = b.replace("\\:", ":")
            d, base = os.path.dirname(n), os.path.basename(n)
            if base.startswith(e.key) and base[len(e.key):len(e.key) + 1] in (" ", ".", ""):
                nn = os.path.join(d, key + base[len(e.key):]).replace("\\", "/")
                src, dst = cat.dir / n, cat.dir / nn
                if src.exists():
                    self._move(src, dst)
                    moves.append((dst, src))
                files.append((a, nn, c))
            else:
                files.append((a, b, c))
        if files:
            set_field(e, "file", join_files(files))
        e.key = key
        self._normalize(cat, e)

    def proper_key(self, key: str, fields: dict) -> str:
        """The key with its author part written the BibGallery way: one hyphen-joined word per
        name word, each starting with a capital ('Van-Der-Waals-2020-Theme', 'Fernandez-Vicente-...').
        Spelling is taken from the bib's first author (or editor) when it has the same letters;
        a key that names someone else (a shortened name, a typo) only gets its first letters capitalised."""
        author, year, theme, suffix = BibUtils.analyse_citation_key(key)
        if not author:
            return key
        flat = lambda x: x.replace("-", "").casefold()
        want = first_author_lastname(fields.get("author") or fields.get("editor") or "") if fields else ""
        same = bool(want) and flat(want) == flat(author)
        words = author.split("-")
        if not (any(w[:1].islower() for w in words) or (same and want.count("-") != author.count("-"))):
            return key  # already fine (also ALL-CAPS keys such as ICON-2025-...)
        fixed = want if same else "-".join(w[:1].upper() + w[1:] for w in words)
        return f"{fixed}-{year}-{theme}{suffix}"

    def fix_key_authors(self, apply=False) -> dict:
        """Find (and with apply=True rename) keys whose author part is not capitalised word by word."""
        if apply:
            self.require_writable()
        with self.lock:
            plan = []
            keys = {k.casefold(): k for k in self.all_keys()}
            for cat, e in self.all_entries():
                fields = {k.lower(): f.value for k, f in e.fields_dict.items()}
                new = self.proper_key(e.key, fields)
                if new == e.key:
                    continue
                clash = keys.get(new.casefold())
                plan.append({"category": cat.name, "key": e.key, "new": new,
                             "author": display_text(fields.get("author") or fields.get("editor") or ""),
                             "clash": clash if clash and clash != e.key else None})
            if not apply:
                return {"changes": plan}
            done, touched = {}, set()
            for item in plan:
                if item["clash"]:
                    continue
                cat = self.categories[item["category"]]
                e = next(x for x in cat.lib.entries if x.key == item["key"])
                moves = []
                try:
                    self._rekey(cat, e, item["new"], moves)
                except Exception as ex:
                    for dst, src in reversed(moves):
                        try:
                            self._move(dst, src)
                        except Exception:
                            pass
                    e.key = item["key"]
                    item["error"] = str(ex)
                    continue
                done[item["key"]] = item["new"]
                touched.add(cat.name)
            for name in touched:
                cat = self.categories[name]
                cat.lib = bibtexparser.parse_string(bibtexparser.write_string(cat.lib))  # re-index keys
                self._write(cat)
            self.note(f"~ fixed the author part of {len(done)} keys")
            return {"changes": plan, "renamed": done}

    def rename_theme(self, category: str, old: str, new: str) -> dict:
        """Every entry of `category` in theme `old` gets the key Author-Year-<new>[-n]; files named
        after the old key are renamed with it. Keys change, so citations in papers must follow."""
        self.require_writable()
        new = clean_theme(new)
        if not new:
            raise LibraryError("Empty theme name")
        with self.lock:
            cat = self._cat(category)
            entries = [e for e in cat.lib.entries
                       if (BibUtils.analyse_citation_key(e.key)[2] or "Temp") == old]
            if not entries:
                raise LibraryError(f"No entries in theme {old}")
            if new == old:
                return {"theme": new, "renamed": {}}
            if old == "Temp" and any(BibUtils.analyse_citation_key(e.key)[0] is None for e in entries):
                raise LibraryError("Temp holds keys that are not Author-Year-Theme; rename those entries one by one")
            renamed, moves = {}, []
            try:
                for e in entries:
                    author, year, _, suffix = BibUtils.analyse_citation_key(e.key)
                    want = f"{author}-{year}-{new}{suffix}"
                    keys = self.all_keys() - {e.key}
                    low = {k.casefold() for k in keys}
                    key = want if want.casefold() not in low else self.suggest_key(author, year, new, exclude_key=e.key)
                    renamed[e.key] = key
                    self._rekey(cat, e, key, moves)
            except Exception:
                for dst, src in reversed(moves):  # put the files back; the bib is reloaded below
                    try:
                        self._move(dst, src)
                    except Exception:
                        pass
                self._load(cat)
                raise
            cat.lib = bibtexparser.parse_string(bibtexparser.write_string(cat.lib))  # re-index keys
            self._write(cat)
            stars = self.starred_themes(category)
            if old in stars:
                self.theme_stars[category] = sorted((stars - {old}) | {new})
                self._save_theme_stars()
            self.note(f"~ theme {category}/{old} -> {new} ({len(renamed)} keys)")
            return {"theme": new, "renamed": renamed}

    @staticmethod
    def entry_stem(entry: Entry) -> str:
        """'<key> <Title>' (title cleaned for the file system): the stem of every file of the entry."""
        return f"{entry.key} {safe_filename_title(field_str(entry, 'title'))}".strip()

    @classmethod
    def expected_pdf_name(cls, entry: Entry) -> str:
        """The one name an entry's PDF may have: '<key> <Title>.pdf'."""
        return cls.entry_stem(entry) + ".pdf"

    @classmethod
    def expected_renames(cls, entry: Entry) -> list:
        """Files of the entry not named the strict way: the PDF '<key> <Title>.pdf', the images
        '<key> <Title> 1.jpg', '… 2.jpg', … numbered in the order the entry lists them (all JPEG).
        -> [{"from", "to", "convert"}] (convert: not a JPEG yet). Entries linking several PDFs are left
        to the "keep one PDF" step."""
        stem = cls.entry_stem(entry)
        names = [b.replace("\\:", ":") for _, b, _ in split_files(field_str(entry, "file"))]
        pdfs = [n for n in names if n.lower().endswith(".pdf")]
        out = []
        if len(pdfs) == 1 and "/" not in pdfs[0] and _nfc(pdfs[0]) != _nfc(stem + ".pdf"):
            out.append({"from": pdfs[0], "to": stem + ".pdf", "convert": False})
        imgs = [n for n in names if n.lower().endswith(IMG_EXT) and "/" not in n]
        for i, n in enumerate(imgs, 1):
            want = f"{stem} {i}.jpg"
            if _nfc(n) != _nfc(want):
                out.append({"from": n, "to": want, "convert": not n.lower().endswith((".jpg", ".jpeg"))})
        return out

    def _apply_renames(self, cat: Category, entry: Entry, only_simple=False) -> int:
        """Rename (and convert to JPEG) the entry's files to their strict names; updates the `file`
        field, does not write the bib. only_simple: plain renames of files already JPEG (no PDF, no
        conversion), for automatic tidying after an image is added, removed or moved."""
        moves = self.expected_renames(entry)
        if only_simple:
            moves = [m for m in moves if not m["convert"] and not m["from"].lower().endswith(".pdf")]
        moves = [m for m in moves if (cat.dir / m["from"]).exists()]
        if not moves:
            return 0
        sources = {_nfc(m["from"]).lower() for m in moves}
        for m in moves:  # a target may only be one of the files being moved (renumbering)
            if (cat.dir / m["to"]).exists() and _nfc(m["to"]).lower() not in sources:
                raise LibraryError(f"A file named {m['to']} already exists")
        trash, staged = None, []
        for m in moves:  # two steps through hidden names: renumbering may swap names, and case-only renames
            src = cat.dir / m["from"]
            tmp = cat.dir / f".rename-{uuid.uuid4().hex}{'.jpg' if m['convert'] else src.suffix}"
            if m["convert"]:
                tmp.write_bytes(to_jpeg(src.read_bytes()))
                trash = trash or self._trash_dir(f"{entry.key}-converted")
                shutil.move(str(src), trash / src.name)
            else:
                os.replace(src, tmp)
            staged.append((tmp, m))
        done = {}
        for tmp, m in staged:
            os.replace(tmp, cat.dir / m["to"])
            done[_nfc(m["from"])] = m["to"]
        files = split_files(field_str(entry, "file"))
        out = []
        for a, b, c in files:
            n2 = done.get(_nfc(b.replace("\\:", ":")))
            out.append((a, n2, "PDF" if n2.lower().endswith(".pdf") else "JPG image") if n2 else (a, b, c))
        set_field(entry, "file", join_files(out))
        self.note(f"~ names {entry.key}: " + ", ".join(f"{m['from']} -> {m['to']}" for m in moves))
        return len(moves)

    def fix_file_names(self, key: str) -> dict:
        """Rename the entry's PDF and images to their strict names (images become JPEG)."""
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            names = [b.replace("\\:", ":") for _, b, _ in split_files(field_str(entry, "file"))]
            if sum(n.lower().endswith(".pdf") for n in names) > 1:
                raise LibraryError(f"{key} links several PDFs: keep one first (Library clean up)")
            if self._apply_renames(cat, entry):
                self._write(cat)
            return self.entry_view(cat, entry)

    def _tidy_images(self, cat: Category, entry: Entry):
        """After an image was added / removed / moved: renumber JPEGs quietly (never fails the edit)."""
        try:
            self._apply_renames(cat, entry, only_simple=True)
        except Exception as e:
            self.note(f"! renumber images of {entry.key}: {e}")

    def _pdf_name(self, key, title, directory: Path):
        stem = f"{key} {safe_filename_title(title)}".strip()
        name = f"{stem}.pdf"
        n = 2
        while (directory / name).exists():
            name = f"{stem}{n}.pdf"
            n += 1
        return name

    def _next_image_name(self, cat: Category, entry: Entry, base_stem: str = None, ext: str = ".jpg"):
        """'<key> <Title> N.jpg' for a new image: N = one more than the images it has (the next free one).
        Images are always JPEG: the caller converts the data with to_jpeg()."""
        stem = self.entry_stem(entry)
        names = [b.replace("\\:", ":") for _, b, _ in split_files(field_str(entry, "file"))]
        taken = {_nfc(p).lower() for p in names}
        existing = {_nfc(p.name).lower() for p in cat.dir.iterdir()}
        n = sum(p.lower().endswith(IMG_EXT) for p in names) + 1
        while _nfc(f"{stem} {n}.jpg").lower() in existing | taken:
            n += 1
        return f"{stem} {n}.jpg"

    def _append_file(self, entry: Entry, filename: str):
        files = split_files(field_str(entry, "file"))
        ext = os.path.splitext(filename)[1].lower()
        files.append(("", filename, FILE_TYPE.get(ext, ext.lstrip(".").upper())))
        set_field(entry, "file", join_files(files))

    def create_entry(self, category: str, entry_type: str, fields: dict, key: str,
                     pdf_tmp: str = None, force_duplicate=False) -> dict:
        self.require_writable()
        fields = dict(fields)
        if not any(k.lower() == "abstract" and str(v).strip() for k, v in fields.items()):
            doi = next((str(v) for k, v in fields.items() if k.lower() == "doi"), "")
            if doi:  # no abstract in the BibTeX: the DOI's, looked up before taking the lock
                from .metadata import abstract_for_doi
                a = abstract_for_doi(doi, self.settings.get("crossref_email", ""))
                fields["abstract"] = self.NO_ABSTRACT if a == "" else a  # None: no source answered
        with self.lock:
            cat = self._cat(category)
            if not key or BibUtils.analyse_citation_key(key)[0] is None:
                raise LibraryError("Key must look like Author-Year-Theme")
            key = self.proper_key(key, {k.lower(): str(v) for k, v in fields.items() if v})
            if key.casefold() in {k.casefold() for k in self.all_keys()}:
                raise LibraryError(f"Key {key} already exists")
            if not force_duplicate:
                dups = self.duplicates(fields.get("doi", ""), fields.get("title", ""))
                if dups:
                    raise LibraryError("Duplicate of " + ", ".join(d["key"] for d in dups))
            entry = Entry(entry_type or "article", key, [])
            for k, v in fields.items():
                if v not in (None, "") and k.lower() != "file" and k.lower() not in RETIRED_FIELDS:
                    entry.set_field(Field(k, str(v)))
            if pdf_tmp:
                src = self._tmp_path(pdf_tmp)
                name = self._pdf_name(key, fields.get("title", ""), cat.dir)
                shutil.move(str(src), cat.dir / name)
                self._append_file(entry, name)
            if self.auto_star:  # new entries start starred (setting auto_star_new)
                set_field(entry, "star", "true")
            self._normalize(cat, entry)
            cat.lib.add(entry)
            self._write(cat)
            self.note(f"+ {key} -> {category}")
            return self.entry_view(cat, entry, full=True)

    # ---------------------------------------------------------------- importing a .bib file
    @staticmethod
    def parse_bib_file(text: str) -> tuple:
        """Every entry of a .bib file (@string macros resolved) -> ([(entry_type, key, fields)], number of blocks
        that could not be read)."""
        lib = bibtexparser.parse_string(text or "")
        out = [(e.entry_type.lower(), e.key, {k: str(f.value) for k, f in e.fields_dict.items()}) for e in lib.entries]
        return out, len(lib.failed_blocks)

    @staticmethod
    def entry_text(entry_type: str, key: str, fields: dict) -> str:
        """One entry as BibTeX (for the new-entry page, one at a time)."""
        lib = bibtexparser.Library([Entry(entry_type, key, [Field(k, v) for k, v in fields.items()])])
        return bibtexparser.write_string(lib).strip() + "\n"

    def import_plan(self, text: str, category: str = None, theme: str = "", keep_keys=False) -> dict:
        """What importing every entry of a .bib file into one category would do, entry by entry: its key
        (Author-Year-<theme>, or the file's own key when keep_keys and it is already of that form; a key taken
        gets the next free -n), and whether it looks like an entry already in the library or earlier in the file."""
        from .metadata import key_parts
        items, failed = self.parse_bib_file(text)
        theme = clean_theme(theme or "") or "Temp"
        with self.lock:
            taken = {k.casefold() for k in self.all_keys()}
            seen_doi, seen_title, plan = {}, {}, []
            for i, (etype, okey, fields) in enumerate(items):
                low = {k.lower(): v for k, v in fields.items() if v}
                author, year = key_parts(low)
                a, y, t, _ = BibUtils.analyse_citation_key(okey or "")
                kept = bool(keep_keys and a and y and t and (a[0].isupper() or has_han(a[0])))
                if kept:
                    base = self.proper_key(okey, low)
                    a, y, t, sfx = BibUtils.analyse_citation_key(base)
                    base = f"{a}-{y}-{t}"
                else:
                    base = f"{key_author(author, keep_caps=True) or 'Anon'}-{(year or '0000')[:4]}-{theme}"
                key, n = base, 2
                if kept and okey and okey.casefold() not in taken and self.proper_key(okey, low) == okey:
                    key = okey  # the file's key, exactly, when it is free and well-formed
                while key.casefold() in taken:
                    key, n = f"{base}-{n}", n + 1
                taken.add(key.casefold())
                d, tt = norm_doi(low.get("doi", "")), norm_title(low.get("title", ""))
                in_file = seen_doi.get(d) if d else None
                if in_file is None and tt and len(tt) > 12:
                    in_file = seen_title.get(tt)
                if d:
                    seen_doi.setdefault(d, i)
                if tt:
                    seen_title.setdefault(tt, i)
                dups = [x["key"] for x in self.duplicates(low.get("doi", ""), low.get("title", ""))]
                plan.append({"i": i, "type": etype, "orig_key": okey, "key": key, "kept": key == okey,
                             "title": strip_latex(low.get("title", "")), "author": strip_latex(low.get("author") or low.get("editor") or ""),
                             "year": year, "duplicates": dups, "dup_in_file": in_file,
                             "bibtex": self.entry_text(etype, key, fields)})
            themes = {t for t, _ in self.themes(category)} if category in self.categories else set()
        uses = any(not x["kept"] for x in plan)  # the theme makes at least one key
        return {"entries": plan, "failed": failed, "theme": theme, "new_theme": uses and theme not in themes}

    def abstracts_for(self, texts, skip=()) -> dict:
        """{normalised DOI: abstract or N/A} for the entries of these .bib texts that have a DOI and no abstract,
        looked up in parallel (call it outside the lock: each lookup can take seconds). skip: entry indexes
        of a single text not to look up."""
        from concurrent.futures import ThreadPoolExecutor
        from .metadata import abstract_for_doi
        dois = set()
        for text in texts:
            for i, (_, _, fields) in enumerate(self.parse_bib_file(text)[0]):
                low = {k.lower(): v for k, v in fields.items()}
                if i not in skip and norm_doi(low.get("doi", "")) and not str(low.get("abstract", "")).strip():
                    dois.add(norm_doi(low["doi"]))
        if not dois:
            return {}
        email = self.settings.get("crossref_email", "")
        with ThreadPoolExecutor(max_workers=min(6, len(dois))) as ex:
            found = dict(zip(dois, ex.map(lambda d: abstract_for_doi(d, email), dois)))
        return {d: a or self.NO_ABSTRACT for d, a in found.items() if a is not None}  # "": answered, none

    def import_entries(self, text: str, category: str, theme: str = "", keep_keys=False, skip=(),
                       abstracts=None) -> dict:
        """Import every entry of a .bib file into one category at once (one write of its bib), except the
        indexes in skip. Same as creating each on the new-entry page, without a PDF; new entries start starred.
        An entry with a DOI and no abstract gets the DOI's abstract (abstracts: already looked up)."""
        self.require_writable()
        if abstracts is None:
            abstracts = self.abstracts_for([text], set(skip or ()))
        with self.lock:
            cat = self._cat(category)
            plan = self.import_plan(text, category, theme, keep_keys)
            items, _ = self.parse_bib_file(text)
            skip, added = set(skip or ()), []
            for p in plan["entries"]:
                if p["i"] in skip:
                    continue
                etype, _, fields = items[p["i"]]
                entry = Entry(etype or "article", p["key"], [])
                for k, v in fields.items():
                    if v not in (None, "") and k.lower() != "file" and k.lower() not in RETIRED_FIELDS:
                        entry.set_field(Field(k, str(v)))
                low = {k.lower(): v for k, v in fields.items()}
                if not str(low.get("abstract", "")).strip() and abstracts.get(norm_doi(low.get("doi", ""))):
                    set_field(entry, "abstract", abstracts[norm_doi(low["doi"])])
                if self.auto_star:
                    set_field(entry, "star", "true")
                self._normalize(cat, entry)
                cat.lib.add(entry)
                added.append(p["key"])
            if added:
                self._write(cat)
                self.note(f"+ {len(added)} entries imported -> {category}")
            return {"added": added, "skipped": len(plan["entries"]) - len(added), "category": category}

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
                    if dst.exists() and not _same_file(src, dst):
                        raise LibraryError(f"Target file exists: {dst.name}")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if dst.exists():  # the same file, only the letter case changes
                        self._move(src, dst)
                    else:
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
                self._drop_if_empty(old_cat)
            self.note(f"~ {key}" + (f" -> {new.key}" if new.key != key else "")
                      + (f" ({old_cat.name} -> {new_cat.name})" if new_cat is not old_cat else ""))
            return self.entry_view(new_cat, new, full=True)

    # ---------------------------------------------------------------- for an AI tool (mcp_server.py)
    def structure(self) -> list:
        """Every category with its themes (most papers first), their sizes and a few example titles:
        what an AI tool needs to file new papers where the user would."""
        with self.lock:
            out = []
            for name, cat in sorted(self.categories.items(), key=lambda kv: kv[0].lower()):
                themes = {}
                for e in cat.lib.entries:
                    t = BibUtils.analyse_citation_key(e.key)[2] or "Temp"
                    themes.setdefault(t, []).append(display_text(field_str(e, "title")))
                out.append({"category": name, "entries": len(cat.lib.entries),
                            "themes": [{"theme": t, "entries": len(ts), "examples": ts[:3]}
                                       for t, ts in sorted(themes.items(), key=lambda kv: (-len(kv[1]), kv[0].lower()))]})
            return out

    def _match_category(self, name: str) -> str:
        """An existing category spelt another way (case, spaces) is that category; else the cleaned new name."""
        clean = clean_theme(name or "")
        return next((c for c in self.categories if c.casefold() == clean.casefold()), self._title_words(clean))

    @staticmethod
    def _title_words(name: str) -> str:
        """A new name the way the library writes them: 'origami-robots' -> 'Origami-Robots' ('3D' stays)."""
        return "-".join(w[:1].upper() + w[1:] for w in name.split("-"))

    def _match_theme(self, theme: str, category: str = None) -> str:
        """An existing theme spelt another way is that theme (in the category first, then anywhere)."""
        clean = clean_theme(theme or "")
        for cat in ([category] if category in self.categories else []) + [None]:
            hit = next((t for t, _ in self.themes(cat) if t.casefold() == clean.casefold()), None)
            if hit:
                return hit
        return self._title_words(clean)

    def add_papers(self, items: list, allow_duplicates=False) -> dict:
        """items: [{bibtex, category, theme}] (one bibtex may hold several entries, all filed together).
        Keys are made Author-Year-Theme; a category that does not exist yet is created. Entries that look
        like papers already in the library are skipped unless allow_duplicates. The BibTeX is taken as it
        is: tidying it is the clean-up's job (browser extension)."""
        self.require_writable()
        out, created = [], []
        abstracts = self.abstracts_for([it.get("bibtex", "") for it in items or []])  # before the lock
        with self.lock:
            for n, it in enumerate(items or []):
                category = self._match_category(it.get("category", ""))
                theme = self._match_theme(it.get("theme", ""), category)
                if not category or not theme:
                    out.append({"item": n, "error": "Needs a category and a theme"})
                    continue
                text = it.get("bibtex", "")
                plan = self.import_plan(text, category, theme)
                if plan["failed"]:
                    out.append({"item": n, "error": f"{plan['failed']} BibTeX block(s) could not be read (check braces)"})
                if not plan["entries"]:
                    if not plan["failed"]:
                        out.append({"item": n, "error": "No BibTeX entry found"})
                    continue
                skip = []
                for p in plan["entries"]:
                    why = ("already in the library: " + ", ".join(p["duplicates"]) if p["duplicates"]
                           else "repeated earlier in the same bibtex" if p["dup_in_file"] is not None else "")
                    if why and not allow_duplicates:
                        skip.append(p["i"])
                        out.append({"item": n, "title": p["title"], "skipped": why})
                if len(skip) == len(plan["entries"]):
                    continue
                if category not in self.categories:
                    self.create_category(category)
                    created.append(category)
                new_theme = theme not in {t for t, _ in self.themes()}
                added = set(self.import_entries(text, category, theme, False, skip, abstracts)["added"])
                for p in plan["entries"]:
                    if p["key"] in added:
                        out.append({"item": n, "key": p["key"], "title": p["title"], "category": category,
                                    "theme": theme, "new_theme": new_theme})
        return {"results": out, "new_categories": created}

    def key_check(self, e: Entry) -> dict:
        """Whether a key follows the rule Author-Year-Theme[-n] for its own bib: the author part is the first
        author's (or editor's) last name written as key_author does, the year the bib's year. A hand-made key
        may differ on purpose (an organisation's acronym, a shortened name): this only says what the rule gives."""
        from .metadata import key_parts
        a, y, t, sfx = BibUtils.analyse_citation_key(e.key)
        author, year = key_parts({k.lower(): f.value for k, f in e.fields_dict.items() if f.value})
        want_a = key_author(author or "", keep_caps=True) or "Anon"
        want_y = (year or "0000")[:4]
        theme = clean_theme(t or "") or "Temp"
        if a is None:
            return {"ok": False, "why": "not of the form Author-Year-Theme", "rule": f"{want_a}-{want_y}-{theme}"}
        flat = lambda x: x.replace("-", "").casefold()
        why = []
        if flat(a) != flat(want_a):
            why.append(f"author part {a!r}, the bib's first author gives {want_a!r}")
        elif a != want_a and self.proper_key(e.key, {k.lower(): f.value for k, f in e.fields_dict.items()}) != e.key:
            why.append(f"author part {a!r} should be written {want_a!r}")
        if y != want_y:
            why.append(f"year {y}, the bib says {want_y}")
        return {"ok": not why, "why": "; ".join(why), "rule": f"{want_a}-{want_y}-{t}"}

    def _check_new_key(self, key: str, new_key: str) -> str:
        """A key given by hand (by an AI tool): must be Author-Year-Theme[-n], usable in a file name, and free."""
        k = unicodedata.normalize("NFC", (new_key or "").strip())
        a, y, t, _ = BibUtils.analyse_citation_key(k)
        if not a or not t or "::" in k:
            raise LibraryError(f"{k!r} is not of the form Author-Year-Theme (e.g. Smith-2020-Origami-Robots)")
        if not (a[0].isupper() or has_han(a[0])) or not re.fullmatch(r"[^\W\d_][\w'’-]*", a):
            raise LibraryError(f"The author part {a!r} must be a name starting with a capital (words joined by hyphens)")
        if not re.fullmatch(r"[\w-]+", k) or "--" in k or k.endswith("-"):
            raise LibraryError(f"{k!r}: letters, digits and single hyphens only (it names the paper's files)")
        if k.casefold() != key.casefold() and k.casefold() in {x.casefold() for x in self.all_keys()}:
            raise LibraryError(f"Key {k} already exists (keys differing only in case count as the same)")
        return k

    def update_paper(self, key: str, fields: dict = None, theme: str = None, category: str = None,
                     entry_type: str = None, add_note: str = None, new_key: str = None,
                     edit_notes: list = None) -> dict:
        """Change an entry's BibTeX fields (an empty value removes the field), its theme (which changes
        its key: Author-Year-<theme>, files renamed along), its key itself (new_key, checked by
        _check_new_key; files renamed along), its category (created if new; files move along),
        its type, and/or its notes: edit_notes [{note: n (1-based, as listed), text}] rewrites note n, or
        deletes it when text is empty (all checked first, written at once); add_note adds one after them.
        BibGallery's own fields (file, star, notes...) are not set as fields here."""
        self.require_writable()
        note_edits = {}
        for x in edit_notes or []:
            try:
                n = int(x.get("note"))
            except (TypeError, ValueError, AttributeError):
                raise LibraryError("edit_notes: each item needs note (its number, from 1) and text")
            if n in note_edits:
                raise LibraryError(f"edit_notes: note {n} is given twice")
            note_edits[n] = clean_note(str(x.get("text") or ""))
        if new_key and theme is not None:
            raise LibraryError("Give either theme or new_key, not both (the theme is part of the key)")
        with self.lock:
            cat, old = self.find(key)
            if note_edits:
                have = len(get_notes(old))
                bad = sorted(n for n in note_edits if not 1 <= n <= have)
                if bad:
                    raise LibraryError(f"No note {bad[0]}: the paper has {have} note(s), numbered from 1")
            new = Entry((entry_type or old.entry_type).lower().lstrip("@"), old.key,
                        [Field(f.key, f.value) for f in old.fields])
            for k, v in (fields or {}).items():
                kl = k.lower()
                if kl in self.INTERNAL_FIELDS or kl in RETIRED_FIELDS:
                    raise LibraryError(f"The field {k!r} is BibGallery's own and cannot be set here")
                have = next((f.key for f in new.fields if f.key.lower() == kl), None)
                if v in (None, ""):
                    if have:
                        new.pop(have)
                else:
                    set_field(new, have or kl, str(v))
            target = self._match_category(category) if category else cat.name
            if not target:
                raise LibraryError("Empty category name")
            if theme is not None:
                a, y, t, _ = BibUtils.analyse_citation_key(key)
                t2 = self._match_theme(theme, target)
                if not t2:
                    raise LibraryError("Empty theme")
                if t2 != t:
                    new.key = self.suggest_key(a, y, t2, exclude_key=key)
            if new_key:
                new.key = self._check_new_key(key, new_key)
            if target not in self.categories:
                self.create_category(target)
            self.update_entry(key, self.entry_bibtex(new), target)
            if note_edits:
                c2, e2 = self.find(new.key)
                notes = [note_edits.get(i + 1, t) for i, t in enumerate(get_notes(e2))]
                notes = [t for t in notes if t]  # an empty text deletes the note
                if notes:
                    set_field(e2, "biji", NOTE_SEP.join(notes))
                elif "biji" in e2.fields_dict:
                    e2.pop("biji")
                self._write(c2)
                self.note(f"notes of {new.key}: " + ", ".join(
                    f"{'deleted' if not t else 'edited'} {n}" for n, t in sorted(note_edits.items())))
            if add_note and add_note.strip():
                self.set_note(new.key, None, add_note)
            c2, e2 = self.find(new.key)
            return {**self.entry_view(c2, e2, full=True), "key_check": self.key_check(e2)}

    def attach_pdf_from(self, key: str, path: str = "", url: str = "", replace=False) -> dict:
        """The entry's PDF from a file on this computer (copied; the original stays where it is) or from a
        URL (downloaded). A file already inside the library folder (a stray PDF) is moved in instead, as the
        clean-up does. Named '<key> <Title>.pdf' in the entry's folder; a PDF it already has is kept unless
        replace (then it goes to .trash). The full-text index picks the new PDF up by itself."""
        self.require_writable()
        if bool(path) == bool(url):
            raise LibraryError("Give either a path or a url")
        cat, entry = self.find(key)
        have = self.entry_view(cat, entry)["pdf"]
        if have and not replace:
            raise LibraryError(f"{key} already has a PDF ({have}); pass replace to swap it (the old one goes to .trash)")
        if path:
            src = Path(os.path.expanduser(path.strip().strip('"'))).resolve()
            if not src.is_file():
                raise LibraryError(f"No such file: {src}")
            with open(src, "rb") as f:
                if f.read(1024).find(b"%PDF") < 0:
                    raise LibraryError(f"Not a PDF: {src.name}")
            if _inside(src, self.root.resolve()):  # a stray PDF of the library: move it, like the clean-up
                return self.adopt_file(src.relative_to(self.root.resolve()).as_posix(), key, replace_pdf=True)
            if src.stat().st_size > 200 * 1024 * 1024:
                raise LibraryError("The PDF is larger than 200 MB")
            data = src.read_bytes()
        else:
            from . import pdffind
            if not re.match(r"https?://", url.strip(), re.I):
                raise LibraryError("The url must start with http:// or https://")
            try:
                data = pdffind.download(url.strip(), timeout=90)
            except pdffind.NotAPdf as e:
                raise LibraryError(f"The url did not give a PDF ({e}). Download it in the browser and give its path instead.")
            except Exception as e:
                raise LibraryError(f"Could not download the PDF: {e}")
        with self.lock:
            cat, entry = self.find(key)
            return self._replace_pdf(cat, entry, data)

    def find_oa_pdf(self, key: str) -> dict:
        """An entry without a PDF gets the first open-access copy found (arXiv, OpenAlex, Unpaywall).
        {found, source, url, pdf} or {found: False, why}."""
        from . import pdffind
        self.require_writable()
        cat, entry = self.find(key)
        if self.entry_view(cat, entry)["pdf"]:
            return {"found": False, "why": "has a PDF already"}
        fields = {k: f.value for k, f in entry.fields_dict.items()}
        r = pdffind.find(fields, self.settings.get("crossref_email", ""))
        if not r["data"]:  # doi: also one found from the title, for the publisher's page
            return {"found": False, "why": "no open-access PDF found" if not r["tried"] else
                    f"{len(r['tried'])} link(s) tried, none gave a PDF", "tried": r["tried"], "doi": r["doi"]}
        with self.lock:
            cat, entry = self.find(key)
            v = self._replace_pdf(cat, entry, r["data"])
        return {"found": True, "source": r["source"], "url": r["url"], "pdf": v["pdf"], "category": v["category"],
                "doi": r["doi"]}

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
            self._drop_if_empty(cat)

    def attach_file(self, key: str, filename: str, data: bytes) -> dict:
        """PDF: becomes THE pdf of the entry (one per key) as '<key> <Title>.pdf'; a previous PDF goes
        to .trash. Images: next '<key> <Title> N.jpg' (converted to JPEG)."""
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            ext = os.path.splitext(filename)[1].lower()
            title = field_str(entry, "title")
            if ext == ".pdf":
                return self._replace_pdf(cat, entry, data)
            if ext in IMG_EXT:
                name, data = self._next_image_name(cat, entry), to_jpeg(data)
            else:
                name = f"{key} {os.path.basename(filename)}"
            (cat.dir / name).write_bytes(data)
            self._append_file(entry, name)
            self._write(cat)
            self.note(f"+ file {name}")
            return self.entry_view(cat, entry, full=True)

    def _replace_pdf(self, cat: Category, entry: Entry, data: bytes = None, src: Path = None) -> dict:
        """New PDF from `data`, or moved in from the file `src` (folder clean-up)."""
        key, title = entry.key, field_str(entry, "title")
        files = split_files(field_str(entry, "file"))
        old_pdfs = [b.replace("\\:", ":") for _, b, _ in files if b.lower().endswith(".pdf")]
        old_stem = os.path.splitext(old_pdfs[0])[0] if old_pdfs else None
        # retire the old PDF(s)
        trash = None
        for old in old_pdfs:  # (not `src`: that is the new PDF's file)
            prev = cat.dir / old
            if prev.exists():
                trash = trash or self._trash_dir(f"{key}-old-pdf")
                shutil.move(str(prev), trash / prev.name)
        name = self._pdf_name(key, title, cat.dir)
        if src is not None:
            shutil.move(str(src), cat.dir / name)
        else:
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
        self._tidy_images(cat, entry)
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
        """pdf_rel = '<Category>/<file>.pdf'. Saves the entry's next '<key> <Title> N.jpg' next to the PDF."""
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
            name = self._next_image_name(cat, entry)
            (cat.dir / name).write_bytes(data if ext.lower() in (".jpg", ".jpeg") else to_jpeg(data))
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
            if src.exists() and _inside(src, cat.dir):  # a bad path pointing elsewhere: only unlinked
                trash = self.root / TRASH_NAME / f"{datetime.now():%Y%m%d-%H%M%S}-{key}-file"
                trash.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), trash / src.name)
            self._tidy_images(cat, entry)  # 1, 3 -> 1, 2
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
            if path.suffix.lower() in (".jpg", ".jpeg") and not data.startswith(b"\xff\xd8"):
                data = to_jpeg(data)
            tmp = path.with_name(f".edit-{uuid.uuid4().hex[:8]}{path.suffix}")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            self.note(f"edited image {match}")
            return self.entry_view(cat, entry)

    def save_pdf(self, pdf_rel: str, data: bytes) -> dict:
        """Overwrite an entry's PDF in place with the annotated copy saved by the PDF viewer
        (pdf_rel = '<Category>/<file>.pdf'). The previous version goes to Library/.trash."""
        self.require_writable()
        if not data.startswith(b"%PDF"):
            raise LibraryError("Not a PDF")
        with self.lock:
            category, _, fname = pdf_rel.partition("/")
            cat = self._cat(category)
            norm = lambda n: unicodedata.normalize("NFC", n)
            entry, match = None, None
            for e in cat.lib.entries:
                for _, b, _ in split_files(field_str(e, "file")):
                    b = b.replace("\\:", ":")
                    if norm(b) == norm(fname):
                        entry, match = e, b
                        break
                if entry:
                    break
            if entry is None or not match.lower().endswith(".pdf") or "/" in match or "\\" in match:
                raise LibraryError(f"No entry in {category} links {fname}")
            path = cat.dir / match
            if not path.exists():
                raise LibraryError(f"{match} is missing")
            shutil.copy2(path, self._trash_dir(f"{entry.key}-annotated") / path.name)
            tmp = path.with_name(f".edit-{uuid.uuid4().hex[:8]}.pdf")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            self.note(f"annotated PDF saved {match}")
            return {"file": match, "key": entry.key}

    def reorder_files(self, key: str, order: list) -> dict:
        """Reorder an entry's images by rewriting the order they are listed in its `file` field
        (the gallery shows them in that order); JPEGs are renumbered to match. Non-image files keep their slots."""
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
            self._tidy_images(cat, entry)  # numbers follow the new order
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
                notes.append(t)  # a new note goes after the other notes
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

    def arrange(self, key: str, items: list) -> dict:
        """Reorder an entry's attachments. items: [{"note": old index} | {"image": file name}, ...], every
        note and image exactly once. Notes are always shown before images, so only the order among the
        notes (-> `biji`) and among the images (-> their slots in `file`) counts."""
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            notes, imgs = get_notes(entry), _images_of(entry)
            norm = lambda s: unicodedata.normalize("NFC", s)
            by_name = {norm(f): f for f in imgs}
            order_n, order_i = [], []
            for it in items or []:
                if "note" in it:
                    order_n.append(int(it["note"]))
                else:
                    order_i.append(by_name.get(norm(str(it.get("image", "")))))
            if sorted(order_n) != list(range(len(notes))) or None in order_i or sorted(order_i) != sorted(imgs):
                raise LibraryError("The notes or images changed meanwhile (the page may be out of date)")
            if notes:
                set_field(entry, "biji", NOTE_SEP.join(notes[i] for i in order_n))
            if order_i != imgs:
                files = split_files(field_str(entry, "file"))
                slots = [k for k, f in enumerate(files) if f[1].lower().endswith(IMG_EXT)]
                by_file = {f[1].replace("\\:", ":"): f for f in files}
                for slot, name in zip(slots, order_i):
                    files[slot] = by_file[name]
                set_field(entry, "file", join_files(files))
                self._tidy_images(cat, entry)
            self._write(cat)
            self.note(f"arranged {len(notes)} notes / {len(imgs)} images of {key}")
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

    def set_star_many(self, keys: list, on: bool) -> dict:
        """Star / unstar several entries at once: one write per category touched."""
        self.require_writable()
        with self.lock:
            touched, done = {}, []
            for key in dict.fromkeys(keys or []):
                cat, entry = self.find(key)
                if on:
                    set_field(entry, "star", "true")
                elif "star" in entry.fields_dict:
                    entry.pop("star")
                else:
                    continue
                touched[cat.name] = cat
                done.append(key)
            for cat in touched.values():
                self._write(cat)
            if done:
                self.note(f"star={'on' if on else 'off'} {len(done)} entries: {', '.join(done)}")
            return {"changed": done}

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
    ODD_CHARS = re.compile("[\u2705\u202f\u200b\ufeff\xa0]")  # ✅, narrow / zero-width / no-break spaces, BOM

    def health(self) -> dict:
        """Library check: every kind of problem, each item with what its fix needs."""
        report = {"multiple_pdfs": [], "missing_files": [], "unlinked_files": [], "bad_keys": [],
                  "odd_chars": [], "duplicate_keys": [], "bad_names": [], "empty_categories": [], "bad_paths": [],
                  "bad_dois": [], "no_abstract": [],
                  "manual_complete": []}  # not a problem: the entries marked complete by hand, to review / undo
        rule = lambda k: bool(self.settings.get(k, config.DEFAULTS[k]))  # the switches on the check page
        seen = {}
        with self.lock:
            trash = self._trash_index()
            for cat in self.categories.values():
                linked = set()
                temp = cat.name.lower() == "temp"
                for e in cat.lib.entries:
                    v = self.entry_view(cat, e)
                    base = {"key": e.key, "category": cat.name, "title": v["title"]}
                    if e.key in seen:
                        report["duplicate_keys"].append({**base, "categories": [seen[e.key], cat.name]})
                    seen.setdefault(e.key, cat.name)
                    if BibUtils.analyse_citation_key(e.key)[0] is None and (rule("check_temp_strict") or not temp):
                        from .metadata import key_parts
                        author, year = key_parts({k: f.value for k, f in e.fields_dict.items()})
                        report["bad_keys"].append({**base, "author": key_author(author or "", keep_caps=True),
                                                   "year": year, "theme": "Temp"})
                    if v["manual_complete"]:
                        report["manual_complete"].append({**base, "pdf": bool(v["pdf"]), "year": v["year"]})
                    pdfs = [f for f in v["files"] if f.lower().endswith(".pdf")]
                    if len(pdfs) > 1:
                        report["multiple_pdfs"].append({**base, "files": pdfs})
                    for p in v["files"]:
                        linked.add(unicodedata.normalize("NFC", p))
                        if not is_plain_name(p):
                            src = self._bad_path_source(cat, p)
                            report["bad_paths"].append({**base, "file": p, "name": _plain(p),
                                                        "found": bool(src), "taken": bool(src) and (cat.dir / _plain(p)).exists()
                                                        and not _same_file(src, cat.dir / _plain(p))})
                        elif not (cat.dir / p).exists():
                            report["missing_files"].append({**base, "file": p,
                                                            "trash": trash.get(_nfc(os.path.basename(p)).lower())})
                    for k, f in e.fields_dict.items():
                        if isinstance(f.value, str) and self.ODD_CHARS.search(f.value):
                            report["odd_chars"].append({**base, "field": k, "value": f.value[:400]})
                        if k.lower() == "doi" and isinstance(f.value, str) and clean_doi(f.value) != f.value.strip():
                            report["bad_dois"].append({**base, "value": f.value.strip()[:300], "fixed": clean_doi(f.value)})
                    if not str(field_str(e, "abstract")).strip():
                        report["no_abstract"].append({**base, "doi": self._abstract_doi(e)})
                    if v["renames"] and len(pdfs) <= 1 and (rule("check_temp_strict") or not temp):
                        report["bad_names"].append({**base, "renames": v["renames"]})
                keys = sorted((e.key for e in cat.lib.entries), key=len, reverse=True)
                for p in sorted(cat.dir.iterdir()):
                    if p.is_file() and p.suffix != ".bib" and not p.name.startswith(".") and unicodedata.normalize("NFC", p.name) not in linked:
                        nm = unicodedata.normalize("NFC", p.name)
                        owner = next((k for k in keys if nm.startswith(unicodedata.normalize("NFC", k) + " ")
                                      or nm.startswith(unicodedata.normalize("NFC", k) + ".")), None)
                        report["unlinked_files"].append({"category": cat.name, "file": nm, "key": owner})
                if cat.name.lower() not in self.KEEP_WHEN_EMPTY and self._is_empty(cat):
                    report["empty_categories"].append({"category": cat.name, "bib": cat.bib_path.name})
        return report

    def _trash_index(self) -> dict:
        """File name (NFC, lower case) -> newest path under Library/.trash, relative to the library."""
        out, root = {}, self.root / TRASH_NAME
        if root.is_dir():
            for p in sorted(root.rglob("*"), key=lambda x: x.as_posix()):  # folders are time-stamped: newest last
                if p.is_file():
                    out[_nfc(p.name).lower()] = p.relative_to(self.root).as_posix()
        return out

    def restore_from_trash(self, key: str, file: str, trash_rel: str) -> dict:
        """A linked file missing on disk, found in .trash: move it back under the name the entry links."""
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            src = (self.root / trash_rel).resolve()
            if (self.root / TRASH_NAME).resolve() not in src.parents or not src.is_file():
                raise LibraryError("That file is no longer in .trash")
            dst = cat.dir / file
            if dst.exists():
                raise LibraryError(f"{file} exists again already")
            shutil.move(str(src), dst)
            self.note(f"restored {file} from {trash_rel}")
            return self.entry_view(cat, entry)

    def strip_odd_chars(self, key: str, field: str) -> dict:
        """Odd invisible characters in one field: no-break / narrow spaces -> space, the rest removed."""
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            if field not in entry.fields_dict:
                raise LibraryError(f"{key} has no field {field}")
            val = entry.fields_dict[field].value
            val = re.sub("[\u202f\xa0]", " ", val)
            val = re.sub("[\u2705\u200b\ufeff]", "", val)
            set_field(entry, field, re.sub(r"  +", " ", val).strip())
            self._write(cat)
            self.note(f"cleaned odd characters in {key}.{field}")
            return self.entry_view(cat, entry)

    def set_doi(self, key: str, doi: str) -> dict:
        """Library check: write the entry's doi field as a bare DOI (10.xxxx/...), or remove it when doi is ""."""
        self.require_writable()
        doi = (doi or "").strip()
        if doi and clean_doi(doi) != doi:
            raise LibraryError(f"Not a bare DOI: {doi}")
        with self.lock:
            cat, entry = self.find(key)
            name = next((k for k in entry.fields_dict if k.lower() == "doi"), "doi")
            if doi:
                set_field(entry, name, doi)
            elif name in entry.fields_dict:
                entry.pop(name)
            self._write(cat)
            self.note(f"doi of {key}: {doi or 'removed'}")
            return self.entry_view(cat, entry)

    NO_ABSTRACT = "N/A"  # the abstract field of an entry whose abstract was looked for and not found

    @staticmethod
    def _abstract_doi(e: Entry) -> str:
        """The DOI to look an entry's abstract up by: its doi field, else its arXiv id's DOI."""
        raw = field_str(e, "doi")
        doi = clean_doi(raw) if raw else ""
        eprint = field_str(e, "eprint").strip()
        if not doi and eprint and (field_str(e, "archiveprefix").lower() == "arxiv" or re.match(r"\d{4}\.\d{4,5}", eprint)):
            doi = "10.48550/arXiv." + re.sub(r"v\d+$", "", eprint)
        return doi

    def find_abstracts(self, keys: list, backup=True) -> dict:
        """Library check: look the abstracts of these entries up by DOI (several at a time, outside the lock),
        then write them, one write per category. Not found (or no DOI): abstract = N/A, so it is not asked
        again. An entry no source could be asked about (offline) is left as it is.
        -> {results: [{key, found, abstract | error}]}"""
        from concurrent.futures import ThreadPoolExecutor
        from .metadata import abstract_for_doi
        self.require_writable()
        with self.lock:
            todo = []
            for k in keys or []:
                try:
                    cat, e = self.find(k)
                except LibraryError:
                    continue
                if not field_str(e, "abstract").strip():
                    todo.append((k, self._abstract_doi(e)))
        email = self.settings.get("crossref_email", "")
        look = lambda kd: abstract_for_doi(kd[1], email) if kd[1] else ""
        with ThreadPoolExecutor(max_workers=6) as ex:
            found = list(ex.map(look, todo)) if todo else []
        out, cats = [], {}
        with self.lock:
            for (k, doi), a in zip(todo, found):
                if a is None:
                    out.append({"key": k, "found": False, "error": "No source answered (offline?); try again later."})
                    continue
                try:
                    cat, e = self.find(k)
                except LibraryError:
                    continue
                if field_str(e, "abstract").strip():  # written meanwhile
                    continue
                name = next((n for n in e.fields_dict if n.lower() == "abstract"), "abstract")
                set_field(e, name, a or self.NO_ABSTRACT)
                cats[cat.name] = cat
                out.append({"key": k, "found": bool(a), "abstract": a[:300] if a else "",
                            "why": "" if a else ("no source has it" if doi else "no DOI")})
            for cat in cats.values():
                self._write(cat, backup=backup)
            n = sum(r.get("found", False) for r in out)
            if cats:
                self.note(f"abstracts: {n} found, {sum('why' in r and not r['found'] for r in out)} N/A")
        return {"results": out}

    def set_abstract(self, key: str, abstract: str) -> dict:
        """Library check: write an entry's abstract (N/A: none to be found)."""
        self.require_writable()
        with self.lock:
            cat, e = self.find(key)
            name = next((n for n in e.fields_dict if n.lower() == "abstract"), "abstract")
            set_field(e, name, (abstract or "").strip() or self.NO_ABSTRACT)
            self._write(cat)
            self.note(f"abstract of {key}: {'set' if abstract.strip() else self.NO_ABSTRACT}")
            return self.entry_view(cat, e)

    NOT_A_PAPER = {"peer-review", "component", "grant", "dataset", "paratext", "erratum", "retraction"}

    def doi_candidates(self, key: str) -> dict:
        """Library check: the works Crossref and OpenAlex find for an entry's title, best first, each with how
        well it matches: {candidates: [{doi, title, author, year, venue, score, match}]}. score: the title words
        in common (Dice), a little more when the year and the first author agree too; match: score >= .9.
        Reviews of a paper, figures, datasets ... are left out."""
        from concurrent.futures import ThreadPoolExecutor
        from .metadata import key_parts, search_openalex, search_title
        with self.lock:
            cat, e = self.find(key)
            title = display_text(field_str(e, "title"))
            author, year = key_parts({k.lower(): f.value for k, f in e.fields_dict.items() if f.value})
        if not title.strip():
            raise LibraryError("The entry has no title to search by")
        email = self.settings.get("crossref_email", "")

        def crossref():
            out = []
            for c in search_title(title, email, rows=6):
                f = c["fields"]
                people = f.get("author", "").split(" and ") if f.get("author") else []
                out.append({"doi": f.get("doi", ""), "title": f.get("title", ""), "year": key_parts(f)[1],
                            "author": people[0] if people else "", "authors": len(people),
                            "venue": f.get("journal") or f.get("booktitle") or f.get("publisher", ""), "type": c.get("type", "")})
            return out

        def safe(fn):
            try:
                return fn()
            except Exception:
                return []
        with ThreadPoolExecutor(2) as ex:
            found = [x for r in ex.map(safe, (crossref, lambda: search_openalex(title, email, 6))) for x in r]
        words = lambda t: set(re.findall(r"[a-z0-9]{3,}", strip_latex(t or "").lower()))
        mine, out, seen = words(title), [], set()
        for c in found:
            d = norm_doi(c["doi"])
            if not d or d in seen or c.get("type") in self.NOT_A_PAPER:
                continue
            seen.add(d)
            theirs = words(c["title"])
            dice = 2 * len(mine & theirs) / (len(mine) + len(theirs)) if mine and theirs else 0
            last = (c["author"].split(",")[0] if "," in c["author"] else (c["author"].split() or [""])[-1])
            same_year = bool(year and c["year"] and year == c["year"])
            same_author = bool(author and last and key_author(author).casefold() == key_author(last).casefold())
            out.append({"doi": d, "title": c["title"], "year": c["year"], "venue": c["venue"],
                        "author": c["author"] + (" et al." if c.get("authors", 0) > 1 else ""),
                        "score": round(min(1.0, dice + 0.05 * same_year + 0.05 * same_author), 2),
                        "same_year": same_year, "same_author": same_author})
        out.sort(key=lambda c: (-c["score"], -c["same_author"], -c["same_year"]))
        for c in out:
            c["match"] = c["score"] >= 0.9
        return {"candidates": out[:3]}

    def check_dois_online(self) -> dict:
        """Library check: the DOIs doi.org does not know ({key, category, title, doi, registered: False}),
        and those it could not be asked about (registered: None). Takes a while: many requests, 8 at a time;
        the store lock is held only to read the DOIs."""
        from concurrent.futures import ThreadPoolExecutor
        from .metadata import doi_registered
        with self.lock:
            todo = []
            for cat, e in self.all_entries():
                raw = next((f.value for k, f in e.fields_dict.items() if k.lower() == "doi"), "")
                doi = clean_doi(raw) if isinstance(raw, str) else ""
                if doi:
                    todo.append({"key": e.key, "category": cat.name, "title": self.entry_view(cat, e)["title"], "doi": doi})
        email = self.settings.get("crossref_email", "")
        with ThreadPoolExecutor(8) as pool:
            found = list(pool.map(lambda x: doi_registered(x["doi"], email), todo))
        bad = [{**x, "registered": r} for x, r in zip(todo, found) if r is not True]
        self.note(f"checked {len(todo)} DOIs online: {sum(r is False for r in found)} unknown to doi.org"
                  + (f", {sum(r is None for r in found)} not answered" if None in found else ""))
        return {"checked": len(todo), "bad": bad}

    def rekey_in_category(self, category: str, key: str, new_key: str) -> dict:
        """Give the entry `key` of one category (a duplicate key, or a key not shaped Author-Year-Theme)
        a new key; its files are renamed to the new key's strict names."""
        self.require_writable()
        with self.lock:
            cat = self._cat(category)
            entry = next((e for e in cat.lib.entries if e.key == key), None)
            if entry is None:
                raise LibraryError(f"No entry {key} in {category}")
            if BibUtils.analyse_citation_key(new_key)[0] is None:
                raise LibraryError("Key must look like Author-Year-Theme")
            if new_key in self.all_keys():
                raise LibraryError(f"Key {new_key} already exists")
            entry.key = new_key
            self._normalize(cat, entry)
            cat.lib = bibtexparser.parse_string(bibtexparser.write_string(cat.lib))  # re-index keys
            entry = next(e for e in cat.lib.entries if e.key == new_key)
            try:
                self._apply_renames(cat, entry)
            except LibraryError as ex:
                self.note(f"! rename files of {new_key}: {ex}")
            self._write(cat)
            self.note(f"~ {key} -> {new_key} ({category})")
            return self.entry_view(cat, entry)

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


    # -------------------------------------------------------- folder clean-up
    @property
    def keep_path(self) -> Path:
        return self.root / KEEP_NAME

    def kept(self) -> list:
        try:
            return sorted(set(json.loads(self.keep_path.read_text(encoding="utf-8"))))
        except (OSError, ValueError):
            return []

    def set_kept(self, rel: str, on: bool) -> list:
        self.require_writable()
        rel = _nfc(rel)
        with self.lock:
            items = set(self.kept())
            (items.add if on else items.discard)(rel)
            tmp = self.keep_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(sorted(items), ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.keep_path)
            self.note(f"clean-up: {'keep' if on else 'unkeep'} {rel}")
            return sorted(items)

    def _clean_path(self, rel: str) -> Path:
        """Library-relative path -> absolute path, refusing anything the library itself needs."""
        root = self.root.resolve()
        p = (root / rel).resolve()
        if root not in p.parents or not p.exists():
            raise LibraryError(f"{rel} is not in the library (moved or deleted already?)")
        if any(part.startswith(".") for part in p.relative_to(root).parts):
            raise LibraryError(f"{rel} is internal to BibGallery")
        for cat in self.categories.values():
            if p == cat.dir.resolve() or p == cat.bib_path.resolve():
                raise LibraryError(f"{rel} is a category folder or bib")
            if p.parent == cat.dir.resolve() and _nfc(p.name) in self._linked(cat):
                raise LibraryError(f"{rel} is already linked in {cat.name}.bib")
        return p

    def _linked(self, cat: Category) -> set:
        return {_nfc(f) for e in cat.lib.entries for f in self.entry_view(cat, e)["files"]}

    def unindexed(self) -> dict:
        """Everything under Library/ that no bib links: stray files in category folders, sub-folders,
        folders without a bib, files at the top level. Dot-files (.trash, lock, ...) are skipped.
        A folder is one item (its contents are not listed one by one)."""
        root = self.root
        kept = set(self.kept())
        items, n_kept = [], 0
        with self.lock:
            cat_dirs = {cat.dir.resolve(): cat for cat in self.categories.values()}
            matcher = _Matcher(self)

            def add(p: Path, cat: Category = None):
                nonlocal n_kept
                rel = p.relative_to(root).as_posix()
                if _nfc(rel) in kept:
                    n_kept += 1
                    return
                try:
                    st = p.stat()
                except OSError:
                    return
                it = {"path": rel, "name": p.name, "dir": p.parent.relative_to(root).as_posix(),
                      "category": cat.name if cat else None, "mtime": int(st.st_mtime)}
                if p.is_dir():
                    files = [f for f in p.rglob("*") if f.is_file() and not f.name.startswith(".")]
                    it.update(kind="folder", count=len(files), size=sum(_size(f) for f in files))
                else:
                    ext = p.suffix.lower()
                    it.update(kind="pdf" if ext == ".pdf" else "image" if ext in IMG_EXT
                              else "bib" if ext == ".bib" else "other", size=st.st_size,
                              suggestions=matcher.suggest(p))
                items.append(it)

            for d in sorted(root.iterdir(), key=lambda x: x.name.lower()):
                if d.name.startswith("."):
                    continue
                cat = cat_dirs.get(d.resolve())
                if cat is None:
                    add(d)
                    continue
                linked = self._linked(cat)
                for e in cat.lib.entries:  # one PDF per entry: entries linking several need a decision
                    v = self.entry_view(cat, e)
                    pdfs = [f for f in v["files"] if f.lower().endswith(".pdf")]
                    if len(pdfs) > 1:
                        info = []
                        for f in pdfs:
                            try:
                                fst = (cat.dir / f).stat()
                                info.append({"file": f, "path": f"{d.name}/{f}", "size": fst.st_size, "mtime": int(fst.st_mtime), "exists": True})
                            except OSError:
                                info.append({"file": f, "path": f"{d.name}/{f}", "size": 0, "mtime": 0, "exists": False})
                        items.append({"path": "pdfs:" + e.key, "kind": "multipdf", "name": e.key, "dir": d.name,
                                      "category": cat.name, "key": e.key, "title": v["title"], "pdfs": info,
                                      "size": sum(x["size"] for x in info), "mtime": max(x["mtime"] for x in info)})
                    elif v["renames"] and "names:" + e.key not in kept and "pdfname:" + e.key not in kept:
                        moves = [m for m in v["renames"] if (cat.dir / m["from"]).exists()]
                        if not moves:
                            continue  # files missing on disk: the health report lists them
                        pdf_path = f"{d.name}/{v['pdf']}" if v["pdf"] and (cat.dir / v["pdf"]).exists() else None
                        items.append({"path": "names:" + e.key, "kind": "badname", "name": moves[0]["from"], "dir": d.name,
                                      "category": cat.name, "key": e.key, "title": v["title"], "renames": moves,
                                      "pdf_path": pdf_path, "size": 0, "mtime": 0})
                bib_name = cat.bib_path.name
                with os.scandir(d) as it:  # names only; a file stat'ed only when nothing links it
                    names = sorted((x.name, x.is_file()) for x in it)
                for name, is_file in sorted(names, key=lambda x: x[0].lower()):
                    if name.startswith(".") or name == bib_name or (is_file and _nfc(name) in linked):
                        continue
                    add(d / name, cat)
        return {"items": items, "kept": n_kept, "writable": self.writable()}

    def adopt_file(self, rel: str, key: str, replace_pdf=False) -> dict:
        """Link a stray file to an entry. A file already named '<key> ...' in the entry's folder is
        linked as it is; otherwise it is moved and renamed like an attachment (PDF: '<key> <Title>.pdf',
        image: '<pdf stem>N.ext', other: '<key> <name>')."""
        self.require_writable()
        with self.lock:
            src = self._clean_path(rel)
            if not src.is_file():
                raise LibraryError("Only files can be linked to an entry")
            cat, entry = self.find(key)
            ext = src.suffix.lower()
            nm, k = _nfc(src.name), _nfc(key)
            in_place = src.parent == cat.dir.resolve() and (nm.startswith(k + " ") or nm.startswith(k + "."))
            pdf = self.entry_view(cat, entry)["pdf"]
            if ext == ".pdf":
                if pdf and not replace_pdf:
                    raise LibraryError(f"{key} already has a PDF ({pdf})")
                if not pdf and in_place:
                    self._append_file(entry, src.name)
                else:
                    # step aside first: on a case-insensitive disk the new name can equal the old one
                    tmp = cat.dir / f".cleanup-{uuid.uuid4().hex}.pdf"
                    shutil.move(str(src), tmp)
                    try:
                        self._replace_pdf(cat, entry, src=tmp)  # writes the bib and notes
                    except Exception:
                        if tmp.exists():
                            shutil.move(str(tmp), src)
                        raise
                    self.note(f"clean-up: {rel} -> {key}")
                    return self.entry_view(cat, entry)
                name = src.name
            elif in_place:
                name = src.name
                self._append_file(entry, name)
            else:
                if ext in IMG_EXT:
                    name = self._next_image_name(cat, entry)
                    if ext in (".jpg", ".jpeg"):
                        shutil.move(str(src), cat.dir / name)
                    else:  # converted; the original goes to .trash
                        (cat.dir / name).write_bytes(to_jpeg(src.read_bytes()))
                        shutil.move(str(src), self._trash_dir(f"{key}-converted") / src.name)
                else:
                    name, n = f"{key} {src.name}", 2
                    while (cat.dir / name).exists():
                        name = f"{key} {src.stem}{n}{src.suffix}"
                        n += 1
                    shutil.move(str(src), cat.dir / name)
                self._append_file(entry, name)
            self._write(cat)
            self.note(f"clean-up: {rel} -> {key} as {name}")
            return self.entry_view(cat, entry)

    def keep_one_pdf(self, key: str, keep: str) -> dict:
        """An entry links several PDFs: keep `keep` (as its first file), unlink the others and move them
        to .trash. Images named after the previous first PDF are renamed to the kept one's stem."""
        self.require_writable()
        with self.lock:
            cat, entry = self.find(key)
            files = split_files(field_str(entry, "file"))
            unesc = lambda b: b.replace("\\:", ":")
            pdfs = [unesc(b) for _, b, _ in files if unesc(b).lower().endswith(".pdf")]
            if keep not in pdfs:
                raise LibraryError(f"{key} does not link {keep}")
            old_stem, new_stem = os.path.splitext(pdfs[0])[0], os.path.splitext(keep)[0]
            trash, out = None, []
            kept = next(f for f in files if unesc(f[1]) == keep)
            for a, b, c in files:
                n = unesc(b)
                if n.lower().endswith(".pdf"):
                    if not out or out[0] is not kept:
                        out.insert(0, kept)
                    if n != keep and (cat.dir / n).exists():
                        trash = trash or self._trash_dir(f"{key}-extra-pdf")
                        shutil.move(str(cat.dir / n), trash / n)
                    continue
                if new_stem != old_stem and n.startswith(old_stem) and n.lower().endswith(IMG_EXT):
                    n2 = new_stem + n[len(old_stem):]
                    if (cat.dir / n).exists() and not (cat.dir / n2).exists():
                        os.replace(cat.dir / n, cat.dir / n2)
                        out.append((a, n2, c))
                        continue
                out.append((a, b, c))
            set_field(entry, "file", join_files(out))
            self._tidy_images(cat, entry)
            self._write(cat)
            self.note(f"clean-up: {key} keeps {keep}, {len(pdfs) - 1} other PDF(s) -> {TRASH_NAME}")
            return self.entry_view(cat, entry)

    def trash_path(self, rel: str) -> dict:
        """Move a stray file or folder to Library/.trash/<time>-cleanup/<same relative path>."""
        self.require_writable()
        with self.lock:
            src = self._clean_path(rel)
            dest = self._trash_dir("cleanup") / src.relative_to(self.root.resolve())
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), dest)
            self.note(f"clean-up: {rel} -> {TRASH_NAME}")
            return {"trash": dest.relative_to(self.root).as_posix()}

    def open_library_folder(self) -> dict:
        """Open the library root (Library/) in Finder (mac) / Explorer (win). Works on any machine."""
        import subprocess
        p = str(self.root.resolve())
        cmd = {"mac": ["open"], "win": ["explorer"]}.get(config.PLATFORM, ["xdg-open"])
        subprocess.Popen(cmd + [p])
        return {"ok": True, "path": p}

    def reveal_path(self, rel: str) -> dict:
        import subprocess
        root = self.root.resolve()
        p = (root / rel).resolve()
        if root not in p.parents or not p.exists():
            raise LibraryError(f"{rel} is not in the library")
        if config.PLATFORM == "mac":
            subprocess.Popen(["open", "-R", str(p)])
        elif config.PLATFORM == "win":
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p.parent)])
        return {"ok": True}

    def path_to_tmp(self, rel: str) -> str:
        """Copy a stray PDF to the upload area, so the new-entry page can read it."""
        p = self._clean_path(rel)
        if not p.is_file():
            raise LibraryError("not a file")
        return self.save_tmp(p.read_bytes())


def is_absolute_path(p: str) -> bool:
    return p.startswith(("/", "\\")) or (len(p) > 1 and p[1] == ":")


def is_plain_name(p: str) -> bool:
    """The rule for a linked file: a bare name, in the same folder as the category's bib."""
    return bool(p) and "/" not in p and "\\" not in p and not is_absolute_path(p) and p not in (".", "..")


def _plain(p: str) -> str:
    return p.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _inside(p: Path, d: Path) -> bool:
    try:
        p.resolve().relative_to(d.resolve())
        return True
    except ValueError:
        return False


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


_WORD = re.compile(r"[a-z0-9]{3,}")


def _words(text: str) -> frozenset:
    t = unicodedata.normalize("NFKD", text.lower())
    return frozenset(_WORD.findall(re.sub(r"<[^>]+>|[{}\\]", "", t)))


class _Matcher:
    """Guesses which entry a stray file belongs to: (1) its name starts with a key, (2) it is named
    after an entry's PDF (an image 'stem3.jpg'), (3) its name's words look like an entry's title."""

    def __init__(self, store: Store):
        self.store = store
        self.entries = []  # (nfc key, cat, entry, view, title words, pdf stem)
        # indexes, so a file is compared with the few entries it could belong to, not with every entry
        self.by_key, self.by_stem, self.by_word = {}, {}, {}
        for cat, e in store.all_entries():
            v = store.entry_view(cat, e)
            stem = _nfc(os.path.splitext(v["pdf"])[0]) if v["pdf"] else None
            x = (_nfc(e.key), cat, e, v, _words(v["title"]), stem)
            self.entries.append(x)
            self.by_key.setdefault(x[0].casefold(), x)
            if stem:
                self.by_stem.setdefault(stem, []).append(x)
            for w in x[4]:
                self.by_word.setdefault(w, []).append(x)

    def _item(self, x, why, score):
        k, cat, e, v, _, _ = x
        return {"key": e.key, "category": cat.name, "title": v["title"], "year": v["year"],
                "has_pdf": bool(v["pdf"]), "pdf": v["pdf"], "why": why, "score": round(score, 2)}

    def suggest(self, p: Path) -> list:
        nm = _nfc(p.name)
        stem = os.path.splitext(nm)[0]
        out, seen = [], set()

        def push(x, why, score):
            if x[0] not in seen:
                seen.add(x[0])
                out.append(self._item(x, why, score))

        # '<key> <title>.pdf' or '<key>.pdf': the longest key the name starts with, followed by a space or a dot
        cf = nm.casefold()
        for i in sorted((i for i, c in enumerate(cf) if c in " ."), reverse=True):
            if cf[:i] in self.by_key:
                push(self.by_key[cf[:i]], "File name starts with the key", 3)
                break
        base = re.sub(r"\d+$", "", stem)
        for x in self.by_stem.get(base, []):
            push(x, "Named after this entry's PDF", 2.5)
        # drop a leading key-like token, then compare words with titles
        title_part = re.sub(r"^\S+-\d{4}-\S+\s*", "", stem) or stem
        w = _words(title_part)
        if len(w) >= 2:
            scored, cands = [], {}
            for word in w:  # only entries sharing a word can reach 60%
                for x in self.by_word.get(word, []):
                    cands[id(x)] = x
            for x in cands.values():
                if x[4] and x[0] not in seen:
                    s = 2 * len(w & x[4]) / (len(w) + len(x[4]))
                    if s >= 0.6:
                        scored.append((s, x))
            for s, x in sorted(scored, key=lambda t: -t[0])[:3]:
                push(x, f"Title match {round(s * 100)}%", s)
        return out[:4]

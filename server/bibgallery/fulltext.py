"""Full-text index of the PDFs, for asking questions about the library with an AI tool (see mcp_server.py).

Every entry with a PDF, in every category, is indexed. Two layers:

* Text snapshots, shared through Box: Library/.fulltext/<key>.<fp>.json.gz holds the text of each page of one
  PDF (pypdfium2), fp being a fingerprint of the PDF's bytes. Only the writer machine extracts PDFs and writes,
  renames or deletes snapshots; the other machine reads them and never extracts a PDF that has one.
* A search index per machine, outside Box (mac: ~/Library/Application Support/BibGallery, win:
  %LOCALAPPDATA%\\BibGallery): SQLite with an FTS5 table (trigram tokenizer: any language, Chinese included),
  built from the snapshots. A SQLite file must not be synced, so each machine keeps its own.

The index follows the library by itself: after every change (an import, a new PDF, a rename, a move, a delete)
the service asks for a sync, and a background thread handles only PDFs that changed.
"""

import gzip
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

from . import config

def _local_dir() -> Path:
    """Outside the Box folder: the index is large, rebuilt per machine, and a SQLite file must not be synced."""
    import os
    import sys
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/BibGallery"
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "BibGallery"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "bibgallery"


DB_PATH = _local_dir() / "fulltext.sqlite"  # set per library by start()


def db_path_for(library: Path) -> Path:
    """One index per library folder: two libraries on one computer must not share (and empty) one index."""
    tag = hashlib.sha1(str(Path(library).resolve()).encode("utf-8")).hexdigest()[:10]
    return _local_dir() / f"fulltext-{tag}.sqlite"
SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (key TEXT PRIMARY KEY, category TEXT, pdf TEXT, size INTEGER, mtime INTEGER,
  pages INTEGER, chars INTEGER, indexed_at REAL, error TEXT, fp TEXT);
CREATE TABLE IF NOT EXISTS pages (key TEXT, page INTEGER, text TEXT, PRIMARY KEY (key, page));
CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(text, key UNINDEXED, page UNINDEXED, tokenize='trigram');
"""
READ_LIMIT = 60000  # characters of page text per read_paper call
SNAP_DIR = ".fulltext"  # in Library/: a dot folder, so the gallery, the watcher and Library clean up skip it
SNAP_WAIT = 300  # read-only machine: seconds to wait for Box to bring a new PDF's snapshot before extracting itself

_write_lock = threading.Lock()
_wake = threading.Event()
_worker = None
_progress = {"running": False, "done": 0, "todo": 0, "current": None, "last_sync": None}


def available() -> bool:
    try:
        import pypdfium2  # noqa: F401
        return True
    except ImportError:
        return False


def _db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    if "fp" not in {r[1] for r in con.execute("PRAGMA table_info(docs)")}:  # an index made before snapshots
        con.execute("ALTER TABLE docs ADD COLUMN fp TEXT")
    return con


def enabled(store) -> list:
    """Every category: each entry with a PDF is indexed."""
    return list(store.categories)


# ------------------------------------------------------------------ extraction
def _clean(t: str) -> str:
    t = t.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    t = re.sub(r"(\w)-\n(?=[a-z])", r"\1", t)   # words hyphenated across lines
    t = re.sub(r"[ \t ]+", " ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def extract(path: Path) -> list:
    """The text of each page (a scanned PDF without a text layer gives empty pages)."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(path))
    try:
        out = []
        for i in range(len(doc)):
            page = doc[i]
            tp = page.get_textpage()
            out.append(_clean(tp.get_text_range()))
            tp.close()
            page.close()
        return out
    finally:
        doc.close()


# ------------------------------------------------------------------ keeping the index in step with the library
def request_sync():
    """Ask the background thread to bring the index up to date (cheap when nothing changed)."""
    _wake.set()


def start(store):
    global _worker, DB_PATH
    if _worker:
        return
    DB_PATH = db_path_for(store.root)
    old = _local_dir() / "fulltext.sqlite"  # the one index of earlier versions: becomes this library's
    if old.exists() and not DB_PATH.exists():
        try:
            old.rename(DB_PATH)
        except OSError:
            pass
    if not available():
        store.note("! full-text index off: pypdfium2 is not installed (pip install pypdfium2)")
        return

    def loop():
        while True:
            _wake.wait()
            _wake.clear()
            try:
                sync(store)
            except Exception as e:  # noqa: BLE001
                store.note(f"! full-text index: {e}")
            time.sleep(2)  # a burst of changes (Box sync) becomes one pass

    _worker = threading.Thread(target=loop, daemon=True, name="fulltext")
    _worker.start()
    request_sync()


# ------------------------------------------------------------------ text snapshots (shared through Box)
def fingerprint(path: Path, size: int) -> str:
    """The PDF's size and its first and last 256 KB: tells a changed PDF from the same one, without reading it all."""
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 18))
        if size > 1 << 19:
            f.seek(-(1 << 18), os.SEEK_END)
            h.update(f.read())
    return h.hexdigest()[:16]


def _snap_dir(store) -> Path:
    return Path(store.root) / SNAP_DIR


def _snaps(store) -> dict:
    """{key: {fp: path}} of the snapshot files there are."""
    out = {}
    try:
        with os.scandir(_snap_dir(store)) as it:
            for e in it:
                m = re.fullmatch(r"(.+)\.([0-9a-f]{16})\.json\.gz", e.name)
                if m and e.is_file():
                    out.setdefault(m.group(1), {})[m.group(2)] = Path(e.path)
    except FileNotFoundError:
        pass
    return out


def _read_snap(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _write_snap(store, key, fp, cat, pdf, size, pages, err):
    d = _snap_dir(store)
    d.mkdir(exist_ok=True)
    data = {"version": 1, "key": key, "category": cat, "pdf": pdf, "size": size, "fp": fp,
            "error": err, "extracted_at": time.time(), "pages": pages}
    tmp = d / f".{key}.{fp}.tmp"
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    os.replace(tmp, d / f"{key}.{fp}.json.gz")  # whole files only: Box never syncs half a snapshot


# ------------------------------------------------------------------ sync
_waiting = {}  # read-only machine: key -> when it was first seen without a snapshot


def sync(store):
    """Bring this machine's index (and, on the writer, the shared snapshots) up to date with the library's PDFs."""
    with store.lock:
        writer = store.writable()
        want = {}
        for name in enabled(store):
            cat = store.categories[name]
            for e in cat.lib.entries:
                v = store.entry_view(cat, e)
                if v["pdf"]:
                    want[e.key] = (name, v["pdf"], cat.dir / v["pdf"])
    snaps = _snaps(store)
    by_fp = {fp: p for fps in snaps.values() for fp, p in fps.items()}
    with _write_lock:
        con = _db()
        try:
            have = {r["key"]: r for r in con.execute("SELECT key, category, pdf, size, mtime, fp, error FROM docs")}
            for key in set(have) - set(want):
                _drop(con, key)
            con.commit()
            current, todo, n_ex, n_snap, n_wrote, deferred = {}, [], 0, 0, 0, False
            for key, (cat, pdf, path) in want.items():
                try:
                    st = path.stat()
                    size, mtime = st.st_size, int(st.st_mtime)
                    r = have.get(key)
                    same_file = r is not None and (r["size"], r["mtime"]) == (size, mtime)
                    fp = r["fp"] if same_file and r["fp"] else fingerprint(path, size)
                except OSError:
                    continue
                current[key] = fp
                if r is not None and (same_file or r["fp"] == fp):  # this machine has this PDF's text
                    if (r["category"], r["pdf"], r["size"], r["mtime"], r["fp"]) != (cat, pdf, size, mtime, fp):
                        con.execute("UPDATE docs SET category=?, pdf=?, size=?, mtime=?, fp=? WHERE key=?",
                                    (cat, pdf, size, mtime, fp, key))
                    if writer and fp not in snaps.get(key, {}):  # e.g. an index made before snapshots
                        pages = [x[0] for x in con.execute("SELECT text FROM pages WHERE key=? ORDER BY page", (key,))]
                        _write_snap(store, key, fp, cat, pdf, size, pages, r["error"])
                        n_wrote += 1
                    continue
                if fp not in by_fp and not writer and time.time() - _waiting.setdefault(key, time.time()) < SNAP_WAIT:
                    deferred = True  # the writer is making it; Box brings it soon
                    continue
                todo.append((key, cat, pdf, path, size, mtime, fp))
            con.commit()
            _progress.update(running=bool(todo), done=0, todo=len(todo))
            for key, cat, pdf, path, size, mtime, fp in todo:
                _progress["current"] = key
                pages = err = None
                if fp in by_fp:
                    try:
                        s = _read_snap(by_fp[fp])
                        pages, err = s["pages"], s.get("error")
                        n_snap += 1
                    except (OSError, ValueError, KeyError, EOFError):
                        pages = None  # unreadable (half synced?): extract instead
                if pages is None:
                    try:
                        pages = extract(path)
                        err = None if any(pages) else "no text layer (scanned PDF?)"
                    except Exception as e:  # noqa: BLE001
                        pages, err = [], str(e)[:300]
                    n_ex += 1
                if writer and fp not in snaps.get(key, {}):
                    _write_snap(store, key, fp, cat, pdf, size, pages, err)
                    n_wrote += 1
                _drop(con, key)
                con.executemany("INSERT INTO pages (key, page, text) VALUES (?, ?, ?)",
                                [(key, i + 1, t) for i, t in enumerate(pages)])
                con.executemany("INSERT INTO pages_fts (text, key, page) VALUES (?, ?, ?)",
                                [(t, key, i + 1) for i, t in enumerate(pages) if t])
                con.execute("INSERT INTO docs (key, category, pdf, size, mtime, pages, chars, indexed_at, error, fp) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (key, cat, pdf, size, mtime, len(pages), sum(map(len, pages)), time.time(), err, fp))
                con.commit()
                _waiting.pop(key, None)
                _progress["done"] += 1
            n_del = 0
            if writer:  # snapshots of PDFs that are gone, replaced or renamed
                for key, fps in _snaps(store).items():
                    for fp, p in fps.items():
                        if (key not in want or (key in current and current[key] != fp)):
                            try:
                                p.unlink()
                                n_del += 1
                            except OSError:
                                pass
            if todo or n_wrote or n_del:
                store.note(f"full-text index: {n_snap} from snapshots, {n_ex} extracted; "
                           f"{n_wrote} snapshot(s) written, {n_del} removed")
            if deferred:
                threading.Timer(60, request_sync).start()
        finally:
            con.close()
            _progress.update(running=False, current=None, last_sync=time.time())


def _drop(con, key):
    con.execute("DELETE FROM docs WHERE key = ?", (key,))
    con.execute("DELETE FROM pages WHERE key = ?", (key,))
    con.execute("DELETE FROM pages_fts WHERE key = ?", (key,))


# ------------------------------------------------------------------ what the AI tools read
def _first(text, n):
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def _viewer(store, cat, pdf, page=None) -> str:
    from urllib.parse import quote
    port = store.settings.get("port", 8765)
    return f"http://127.0.0.1:{port}/view/{quote(cat)}/{quote(pdf)}" + (f"#page={page}" if page else "")


def _page1_abstract(text: str) -> str:
    """No abstract in the bib: the paper's own, read from its first page (after "Abstract"), else its opening."""
    flat = re.sub(r"\s+", " ", text or "")
    m = re.search(r"\babstract\b[\s:.—–-]*", flat, re.I)
    return flat[m.end():] if m else flat


def _first_pages() -> dict:
    con = _db()
    try:
        return {r["key"]: r["text"] for r in con.execute("SELECT key, text FROM pages WHERE page = 1")}
    finally:
        con.close()


def _paper(store, cat, e, doc, detail=True, page1=None) -> dict:
    v = store.entry_view(cat, e)
    f = {k: x.value for k, x in e.fields_dict.items()}
    if str(f.get("abstract", "")).strip() in ("", store.NO_ABSTRACT):
        f["abstract"] = ""
    if not f["abstract"] and page1:
        f["abstract"] = "(from page 1) " + _page1_abstract(page1)
    out = {"key": e.key, "title": v["title"], "authors": v["author"], "year": v["year"], "venue": v["venue"],
           "category": cat.name, "theme": v["theme"], "starred": v["star"], "pending": v["pending"],
           "pages": doc["pages"] if doc else 0, "indexed": bool(doc and not doc["error"]),
           "notes": v["notes"]}
    if detail:
        out["abstract"] = _first(str(f.get("abstract", "")), 4000)
        out["keywords"] = str(f.get("keywords", ""))
        out["doi"] = v["doi"]
        out["key_check"] = store.key_check(e)
        out["pdf_link"] = _viewer(store, cat.name, v["pdf"]) if v["pdf"] else None
    else:
        out["abstract"] = _first(str(f.get("abstract", "")), 500)
    return out


_page_counts = (None, {})  # (index file's mtime, {key: pages})


def page_counts() -> dict:
    """{key: number of pages} of the indexed PDFs (the list view shows it), read again when the index changes."""
    global _page_counts
    try:
        mt = DB_PATH.stat().st_mtime
    except OSError:
        return {}
    if _page_counts[0] != mt:
        con = _db()
        try:
            _page_counts = (mt, {r["key"]: r["pages"] for r in con.execute("SELECT key, pages FROM docs WHERE pages > 0")})
        finally:
            con.close()
    return _page_counts[1]


def _docs():
    con = _db()
    try:
        return {r["key"]: dict(r) for r in con.execute("SELECT * FROM docs")}
    finally:
        con.close()


def overview(store) -> dict:
    docs = _docs()
    with store.lock:
        cats = []
        for name in enabled(store):
            cat = store.categories[name]
            themes = {}
            for e in cat.lib.entries:
                t = store.entry_view(cat, e)["theme"]
                themes[t] = themes.get(t, 0) + 1
            cats.append({"category": name, "entries": len(cat.lib.entries),
                         "indexed": sum(1 for d in docs.values() if d["category"] == name and not d["error"]),
                         "themes": sorted(themes.items(), key=lambda x: (-x[1], x[0]))})
    return {"categories": cats, "indexing": dict(_progress)}


def papers(store, category=None, theme=None) -> list:
    docs, first = _docs(), _first_pages()
    out = []
    with store.lock:
        for name in enabled(store):
            if category and name.lower() != category.lower():
                continue
            cat = store.categories[name]
            for e in cat.lib.entries:
                p = _paper(store, cat, e, docs.get(e.key), detail=False, page1=first.get(e.key))
                if theme and p["theme"].lower() != theme.lower():
                    continue
                out.append(p)
    return out


def paper(store, key) -> dict:
    with store.lock:
        cat, e = store.find(key)
        if cat.name not in enabled(store):
            raise KeyError(f"{key} is in {cat.name}, which is not in the AI index")
        return _paper(store, cat, e, _docs().get(key), detail=True, page1=_first_pages().get(key))


def _terms(q: str) -> list:
    # phrases in quotes stay phrases; other words are terms. trigram needs 3+ characters per term
    terms = re.findall(r'"([^"]+)"', q) + re.findall(r"[^\s\"]+", re.sub(r'"[^"]*"', " ", q))
    terms = [t.strip(".,;:!?()[]{}") for t in terms]
    return [t for t in terms if len(t) >= 3]


def _fts_query(q: str, op: str) -> str:
    return f" {op} ".join('"' + t.replace('"', '""') + '"' for t in _terms(q))


def _snippet(text: str, terms: list, width=420) -> str:
    """About `width` characters of the page around the spot where most search words come together, words in **bold**."""
    flat = re.sub(r"\s+", " ", text)
    low = flat.lower()
    spots = [m.start() for t in terms for m in re.finditer(re.escape(t.lower()), low)]
    if not spots:
        return flat[:width]
    best = max(spots, key=lambda p: sum(1 for t in terms if t.lower() in low[max(0, p - width // 2):p + width // 2]))
    a = max(0, best - width // 3)
    a = flat.rfind(" ", 0, a) + 1 if a else 0
    cut = flat[a:a + width]
    for t in sorted(terms, key=len, reverse=True):
        cut = re.sub(f"({re.escape(t)})", r"**\1**", cut, flags=re.I)
    return cut.replace("****", "")


def search(store, q: str, category=None, limit=20) -> dict:
    """Pages that contain the words of q (all of them first, then any), best first, with a snippet each."""
    limit = max(1, min(int(limit or 20), 50))
    cats = {c.lower() for c in enabled(store)}
    if category:
        cats &= {category.lower()}
    con = _db()
    try:
        hits, seen = [], set()
        n_terms = len(_fts_query(q, "AND").split(" AND ")) if _fts_query(q, "AND") else 0
        if not n_terms:
            raise ValueError("search words need at least 3 characters")
        for op in (("AND", "OR") if n_terms > 1 else ("AND",)):
            fq = _fts_query(q, op)
            rows = con.execute(
                "SELECT f.key, f.page, f.text, bm25(pages_fts) AS score, d.category, d.pdf "
                "FROM pages_fts f JOIN docs d ON d.key = f.key WHERE pages_fts MATCH ? ORDER BY score LIMIT ?",
                (fq, limit * 4)).fetchall()
            for r in rows:
                if r["category"].lower() not in cats or (r["key"], r["page"]) in seen:
                    continue
                seen.add((r["key"], r["page"]))
                hits.append(r)
            if len(hits) >= limit:
                break
    except sqlite3.OperationalError as e:
        raise ValueError(f"bad search query: {e}")
    finally:
        con.close()
    with store.lock:
        titles = {}
        for r in hits[:limit]:
            if r["key"] not in titles:
                try:
                    cat, e = store.find(r["key"])
                    titles[r["key"]] = store.entry_view(cat, e)["title"]
                except Exception:  # noqa: BLE001
                    titles[r["key"]] = ""
    return {"query": q, "hits": [{"key": r["key"], "title": titles.get(r["key"], ""), "page": r["page"],
                                  "snippet": _snippet(r["text"], _terms(q)),
                                  "link": _viewer(store, r["category"], r["pdf"], r["page"])} for r in hits[:limit]]}


def read(store, key, start=1, end=None) -> dict:
    """The text of pages start..end (1-based, inclusive), cut at READ_LIMIT characters."""
    con = _db()
    try:
        doc = con.execute("SELECT * FROM docs WHERE key = ?", (key,)).fetchone()
        if not doc:
            raise KeyError(f"{key} has no indexed PDF (not in an indexed category, no PDF, or not indexed yet)")
        n = doc["pages"]
        start = max(1, int(start or 1))
        end = min(n, int(end) if end else n)
        rows = con.execute("SELECT page, text FROM pages WHERE key = ? AND page BETWEEN ? AND ? ORDER BY page",
                           (key, start, end)).fetchall()
    finally:
        con.close()
    out, used, last = [], 0, start - 1
    for r in rows:
        if used and used + len(r["text"]) > READ_LIMIT:
            break
        out.append({"page": r["page"], "text": r["text"][:READ_LIMIT]})
        used += len(r["text"])
        last = r["page"]
    return {"key": key, "category": doc["category"], "pages_total": n, "from": start, "to": last,
            "more": last < end, "error": doc["error"], "link": _viewer(store, doc["category"], doc["pdf"]), "pages": out}


def status(store) -> dict:
    docs = _docs()
    return {"available": available(), "categories": enabled(store), "documents": len(docs),
            "errors": {k: d["error"] for k, d in docs.items() if d["error"]}, "indexing": dict(_progress)}

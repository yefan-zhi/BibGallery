"""Local HTTP service (stdlib only). Binds 127.0.0.1."""

import json
import mimetypes
import os
import queue
import re
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import classify, config, exports, fulltext, metadata, render, updates
from .library import LibraryError, Store

STARTED = time.time()  # /api/status reports it, so a client can tell when a restart has finished
ARGV = [sys.executable, os.path.abspath(sys.argv[0]), *sys.argv[1:]]

STATIC = config.SERVER_DIR / "static"
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/plain", ".ftl")
mimetypes.add_type("application/octet-stream", ".bcmap")
mimetypes.add_type("application/octet-stream", ".pfb")
VIEWER_INJECT = ('<link rel="icon" type="image/svg+xml" href="/static/reader-icon.svg">'
                 '<link rel="stylesheet" href="/static/snip.css">'
                 '<link rel="stylesheet" href="/static/imgedit.css">'
                 '<script src="/static/hidescroll.js" defer></script>'
                 '<script src="/static/dropdown.js" defer></script>'
                 '<script src="/static/bibhl.js" defer></script>'
                 '<script src="/static/icons.js"></script>'
                 '<script src="/static/imgedit.js"></script>'
                 '<script src="/static/theme.js"></script>'
                 '<script type="module" src="/static/snip.js"></script></head>')


UI_FILE = config.STATE_DIR / "ui.json"  # this computer's display choices (not the library's settings)


def _ui_theme(new=None):
    """The colour theme (system / light / dark; None = never chosen). With new: save it."""
    try:
        ui = json.loads(UI_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        ui = {}
    if new is not None:
        if new not in ("system", "light", "dark"):
            raise LibraryError("theme: system, light or dark")
        ui["theme"] = new
        UI_FILE.parent.mkdir(parents=True, exist_ok=True)
        UI_FILE.write_text(json.dumps(ui, indent=2) + "\n", encoding="utf-8")
    return ui.get("theme")


class App:
    def __init__(self):
        self.store = Store()
        self.clients = set()
        self.clients_lock = threading.Lock()
        self.export_due = None
        self.static_due, self.static_pending = None, set()  # static pages: written once changes stop for 3 s
        self.last_beat = 0
        self.writer = self.store.heartbeat()
        self.store.note(f"BibGallery on {config.HOSTNAME} ({config.PLATFORM}); library={self.store.root}; "
                        f"{'WRITER' if self.writer else 'READ-ONLY (another machine holds the lock)'}")

    # ---- change propagation
    def broadcast(self, payload: dict):
        data = json.dumps(payload)
        with self.clients_lock:
            for q in list(self.clients):
                q.put(data)

    def after_change(self, names):
        names = sorted(set(names))
        if not names:
            return
        if self.store.writable():
            if exports.static_on(self.store.settings):  # a burst of edits: one rewrite, after it
                self.static_pending |= set(names)
                self.static_due = time.time() + 3
            if self.store.settings.get("auto_export", True):
                self.export_due = time.time() + 3
        fulltext.request_sync()  # new / moved / renamed / deleted PDFs: the AI index follows
        self.broadcast({"type": "change", "categories": names, "version": self.store.version})

    def watch_loop(self):
        while True:
            try:
                names = self.store.poll()
                with self.store.lock:
                    names += list(self.store.dirty)
                    self.store.dirty.clear()
                self.after_change(names)
                if self.static_due and time.time() >= self.static_due:
                    names, self.static_due, self.static_pending = sorted(self.static_pending), None, set()
                    try:
                        exports.write_static(self.store, names)
                    except Exception as e:
                        self.store.note(f"! static html: {e}")
                if self.export_due and time.time() >= self.export_due:
                    self.export_due = None
                    exports.export_all(self.store)
                if time.time() - self.last_beat > 60:
                    self.last_beat = time.time()
                    w = self.store.heartbeat()
                    if w != self.writer:
                        self.writer = w
                        self.store.note("now WRITER" if w else "now READ-ONLY")
                        self.broadcast({"type": "status"})
            except Exception:
                self.store.note("! watcher: " + traceback.format_exc(limit=2))
            time.sleep(1.5)


APP: App = None


def _read_cloud(path: Path, pos: int, n: int) -> bytes:
    """Read a byte range, waiting while Box/File Provider downloads an online-only file
    (macOS raises EDEADLK / EAGAIN until the file is materialized)."""
    import errno
    delay = 0.2
    for _ in range(40):  # up to ~60 s
        try:
            with open(path, "rb") as f:
                f.seek(pos)
                return f.read(n)
        except OSError as e:
            if e.errno not in (errno.EDEADLK, errno.EAGAIN, errno.EBUSY, errno.ETIMEDOUT):
                raise
            time.sleep(delay)
            delay = min(delay * 1.5, 2.0)
    raise OSError(f"timed out waiting for Box to download {path.name}")


def _json_body(handler):
    n = int(handler.headers.get("Content-Length") or 0)
    raw = handler.rfile.read(n) if n else b""
    return raw


class Handler(BaseHTTPRequestHandler):
    server_version = "BibGallery/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet
        pass

    # ---------------------------------------------------------------- guards
    def _host_ok(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1", "localhost")

    def _origin_ok(self):
        origin = self.headers.get("Origin")
        if not origin:
            return True  # curl / local scripts
        if origin.startswith("chrome-extension://") or origin.startswith("moz-extension://"):
            return True
        return urllib.parse.urlparse(origin).hostname in ("127.0.0.1", "localhost")

    # --------------------------------------------------------------- helpers
    def send(self, code=200, body=b"", ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith(("text", "application/json")) else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_file(self, path: Path, cache=False):
        if not path.is_file():
            return self.send(404, {"error": "not found"})
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        code = 200
        if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = size - int(m.group(2))
            end = min(end, size - 1)
            code = 206
        length = end - start + 1
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "max-age=2592000" if cache else "no-cache")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        pos, left = start, length
        while left > 0:
            chunk = _read_cloud(path, pos, min(1 << 20, left))
            if not chunk:
                break
            self.wfile.write(chunk)
            pos += len(chunk)
            left -= len(chunk)

    def _lib_file(self, rel: str) -> Path:
        root = APP.store.root.resolve()
        p = (root / rel).resolve()
        if root not in p.parents:
            raise LibraryError("path outside library")
        return p

    # ------------------------------------------------------------------ GET
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._host_ok():
            return self.send(403, {"error": "bad host"})
        u = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(u.path)
        qs = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        st = APP.store
        try:
            if path == "/":
                return self.send(200, render.index_page(st), "text/html")
            if path == "/all":
                with st.lock:
                    return self.send(200, render.all_page(st), "text/html")
            if path.startswith("/c/"):
                name = path[3:]
                if name not in st.categories:
                    return self.send(404, "unknown category", "text/plain")
                with st.lock:
                    return self.send(200, render.category_page(st, name, dynamic=True), "text/html")
            if path == "/search":
                with st.lock:
                    return self.send(200, render.search_page(st, qs.get("q", "")), "text/html")
            if path.startswith("/view/"):
                rel = path[len("/view/"):]
                # no fragment here: the browser keeps the caller's #page=N across the redirect
                target = "/static/pdfjs/web/viewer.html?file=" + urllib.parse.quote("/files/" + rel)
                return self.send(302, b"", "text/plain", {"Location": target})
            if path.startswith("/files/"):
                return self.send_file(self._lib_file(path[len("/files/"):]))
            if path == "/static/pdfjs/web/viewer.html":
                html = (STATIC / "pdfjs/web/viewer.html").read_text(encoding="utf-8")
                return self.send(200, html.replace("</head>", VIEWER_INJECT, 1), "text/html")
            if path == "/static/icons.js":  # generated from render.ICONS, the single icon set
                return self.send(200, render.icons_js(), "text/javascript")
            if path.startswith("/static/"):
                p = (STATIC / path[len("/static/"):]).resolve()
                if STATIC.resolve() not in p.parents:
                    return self.send(403, {"error": "no"})
                return self.send_file(p, cache="/pdfjs/" in path or "/fonts/" in path)
            if path == "/favicon.ico":
                return self.send_file(config.ROOT / "extension/icons/icon32.png", cache=True)
            if path in ("/new", "/crop", "/import"):
                return self.send_file(STATIC / (path[1:] + ".html"))
            if path.startswith("/tmp/"):
                return self.send_file(st._tmp_path(path[5:]))
            if path == "/events":
                return self.sse()
            if path.startswith("/api/"):
                return self.api_get(path[5:], qs)
            return self.send(404, {"error": "not found"})
        except LibraryError as e:
            return self.send(400, {"error": str(e)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            st.note("! GET " + path + ": " + traceback.format_exc(limit=3))
            return self.send(500, {"error": str(e)})

    def api_get(self, name, qs):
        st = APP.store
        if name == "ui-theme":  # the colour theme chosen in the gallery, for the other pages (static/theme.js)
            return self.send(200, {"theme": _ui_theme()})
        if name.startswith("ai/"):  # for mcp_server.py: the full-text index (takes the store lock itself)
            try:
                return self.send(200, _ai_api(name[3:], qs))
            except (KeyError, ValueError) as e:
                return self.send(400, {"error": str(e).strip("'\"")})
        with st.lock:
            if name == "status":
                return self.send(200, {
                    "ok": True, "host": config.HOSTNAME, "platform": config.PLATFORM, "machine": config.MACHINE_ID, "app_version": config.VERSION,
                    "writable": st.writable(), "lock": st.lock_info(), "version": st.version, "started": STARTED,
                    "library": str(st.root), "migrated": st.root != config.ROOT,
                    "categories": st.categories_summary(), "log": st.log[-30:]})
            if name == "categories":
                return self.send(200, st.categories_summary())
            if name == "themes":
                return self.send(200, [{"theme": t, "count": n} for t, n in st.themes(qs.get("category"))])
            if name == "entry":
                cat, e = st.find(qs["key"])
                return self.send(200, st.entry_view(cat, e, full=True))
            if name == "search":
                return self.send(200, st.search(qs.get("q", "")))
            if name == "suggest-key":
                return self.send(200, {"key": st.suggest_key(qs.get("author", ""), qs.get("year", ""),
                                                             qs.get("theme", ""), qs.get("exclude"))})
            if name == "key-from-name":
                return self.send(200, st.key_from_name(qs.get("name", "")) or {})
            if name == "search-html":
                results, html, sidebar = render.search_content(st, qs.get("q", ""))
                return self.send(200, {"html": html, "sidebar": sidebar, "count": len(results)})
            if name in ("home-html", "all-html"):
                sb, content = (render.index_body if name == "home-html" else render.all_body)(st)
                return self.send(200, {"sidebar": sb, "content": content, "version": st.version})
            if name == "fragment":
                if qs["category"] not in st.categories:  # removed (emptied) since the page loaded
                    return self.send(404, {"error": f"Unknown category {qs['category']!r}"})
                sb, content = render.category_body(st, qs["category"], dynamic=True)
                return self.send(200, {"sidebar": sb, "content": content, "version": st.version})
            if name == "settings":
                return self.send(200, st.settings)
            if name == "entry/bibtex":
                return self.send(200, st.citation_bibtex(qs["key"], latex=qs.get("latex") == "1"), "text/plain")
            if name == "no-pdf":  # ?all=1: every entry (with its PDF, if any), for matching a new PDF
                out = []
                for cat, e in st.all_entries():
                    v = st.entry_view(cat, e)
                    if not v["pdf"] or qs.get("all") == "1":
                        out.append({k: v[k] for k in ("key", "category", "title", "year", "doi", "author", "pdf")})
                return self.send(200, out)
            if name == "health":
                return self.send(200, st.health())
            if name == "update":  # ?force=1: ask GitHub now (Tools → Check now); otherwise at most once a day
                return self.send(200, updates.check(st.settings, force=qs.get("force") == "1"))
            if name == "health/dois-online":  # slow: asks doi.org about every DOI
                return self.send(200, st.check_dois_online())
            if name == "cleanup":
                return self.send(200, st.unindexed())
            if name == "cleanup/kept":
                return self.send(200, st.kept())
            if name == "resolve-file":
                return self.send(200, self.resolve_file(qs.get("path", "")))
        return self.send(404, {"error": "unknown api"})

    def resolve_file(self, raw: str):
        """file:///.../Library/<Cat>/<file>.pdf (any platform) -> {category, file, key}."""
        p = urllib.parse.unquote(raw.removeprefix("file://")).replace("\\", "/")
        p = re.sub(r"^/([A-Za-z]:/)", r"\1", p)
        parts = p.split("/")
        st = APP.store
        for i in range(len(parts) - 1, 0, -1):
            if parts[i - 1] in st.categories and i == len(parts) - 1:
                cat = st.categories[parts[i - 1]]
                fname = parts[i]
                for e in cat.lib.entries:
                    v = st.entry_view(cat, e)
                    if fname in v["files"]:
                        return {"category": cat.name, "file": fname, "key": e.key, "in_library": True}
                return {"category": cat.name, "file": fname, "key": None, "in_library": True}
        return {"in_library": False}

    def sse(self):
        q = queue.Queue()
        with APP.clients_lock:
            APP.clients.add(q)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(f"data: {json.dumps({'type': 'hello', 'version': APP.store.version})}\n\n".encode())
            self.wfile.flush()
            while True:
                try:
                    msg = q.get(timeout=15)
                    self.wfile.write(f"data: {msg}\n\n".encode())
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with APP.clients_lock:
                APP.clients.discard(q)
            self.close_connection = True

    # ----------------------------------------------------------------- POST
    def do_OPTIONS(self):
        self.send(204, b"", "text/plain")

    def do_POST(self):
        if not self._host_ok() or not self._origin_ok():
            return self.send(403, {"error": "forbidden origin"})
        u = urllib.parse.urlparse(self.path)
        name = urllib.parse.unquote(u.path).removeprefix("/api/")
        qs = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        raw = _json_body(self)
        st = APP.store
        try:
            if name in ("tmp", "entry/attach", "snapshot", "entry/replace-image", "pdf/save"):
                data = raw
                body = {}
            else:
                body = json.loads(raw or b"{}")
            res = self.api_post(name, qs, body, raw)
            return self.send(200, res if res is not None else {"ok": True})
        except LibraryError as e:
            return self.send(400, {"error": str(e)})
        except metadata.LookupError_ as e:
            return self.send(404, {"error": str(e)})
        except Exception as e:
            st.note("! POST " + name + ": " + traceback.format_exc(limit=3))
            return self.send(500, {"error": f"{type(e).__name__}: {e}"})

    def api_post(self, name, qs, body, raw):
        st = APP.store
        if name == "ui-theme":
            return {"theme": _ui_theme(body.get("theme"))}
        email = st.settings.get("crossref_email", "")
        if name == "lookup":
            r = metadata.lookup(body.get("doi", ""), body.get("arxiv", ""), body.get("title", ""), email,
                                body.get("pii", ""))
            for item in ([r["result"]] if r["result"] else []) + r["candidates"]:
                item["author_part"], item["year"] = metadata.key_parts(item["fields"])
                item["duplicates"] = st.duplicates(item["fields"].get("doi", ""), item["fields"].get("title", ""))
            return r
        if name == "parse-bibtex":
            import bibtexparser
            lib = bibtexparser.parse_string(body.get("bibtex", ""))
            if not lib.entries:
                raise LibraryError("No BibTeX entry found")
            e = lib.entries[0]
            fields = {k: f.value for k, f in e.fields_dict.items()}
            a, y = metadata.key_parts(fields)
            return {"entry_type": e.entry_type.lower(), "fields": fields, "author_part": a, "year": y,
                    "duplicates": st.duplicates(fields.get("doi", ""), fields.get("title", ""))}
        if name == "suggest-place":  # {bibtex, category?}: the category / theme a new entry likely belongs in
            import bibtexparser
            lib = bibtexparser.parse_string(body.get("bibtex", ""))
            if not lib.entries:
                return {}
            fields = {k: f.value for k, f in lib.entries[0].fields_dict.items()}
            with st.lock:
                cat = body.get("category") if body.get("category") in st.categories else None
                return classify.guess(classify.library_index(st), fields, category=cat)
        if name == "import/plan":  # {bibtex, category?, theme?, keep_keys?}: what importing a .bib file would do
            return st.import_plan(body.get("bibtex", ""), body.get("category"), body.get("theme", ""), body.get("keep_keys", False))
        if name == "import/all":  # {bibtex, category, theme?, keep_keys?, skip?: [index]}: import at once
            return st.import_entries(body.get("bibtex", ""), body["category"], body.get("theme", ""),
                                     body.get("keep_keys", False), body.get("skip") or [])
        if name == "tmp":
            return {"id": st.save_tmp(raw)}
        if name == "entry/create":
            etype, fields, key = body.get("entry_type", "article"), body.get("fields", {}), body.get("key")
            if body.get("bibtex"):
                import bibtexparser
                lib = bibtexparser.parse_string(body["bibtex"])
                if lib.failed_blocks or len(lib.entries) != 1:
                    raise LibraryError("BibTeX must contain exactly one valid entry (check braces)")
                e = lib.entries[0]
                etype, key = e.entry_type.lower(), e.key
                fields = {k: f.value for k, f in e.fields_dict.items()}
            return st.create_entry(body["category"], etype, fields, key, body.get("pdf_tmp"), body.get("force", False))
        if name == "entry/update":
            return st.update_entry(body["key"], body["bibtex"], body.get("category"))
        if name == "theme/star":
            return {"starred": st.set_theme_star(body["category"], body["theme"], bool(body.get("star", True)))}
        if name == "category/star":  # {category, star}: shown first on the landing / All Entries pages
            return {"starred": st.set_category_star(body["category"], bool(body.get("star", True)))}
        if name == "theme/rename":
            return st.rename_theme(body["category"], body["theme"], body["name"])
        if name == "keys/fix-authors":  # {apply?: bool} -> {changes: [...], renamed?: {old: new}}
            return st.fix_key_authors(bool(body.get("apply")))
        if name == "category/rename":
            return st.rename_category(body["category"], body["name"], bool(body.get("merge")))
        if name == "entry/pending":
            return st.set_flag(body["key"], "pending", bool(body.get("pending", True)))
        if name == "entry/note":  # {key, index?: int, text?: str, delete?: bool}
            return st.set_note(body["key"], body.get("index"), None if body.get("delete") else body.get("text", ""))
        if name == "entry/complete":
            return st.set_flag(body["key"], "complete", bool(body.get("complete", True)))
        if name == "library/open-folder":  # the library folder in Finder / Explorer
            return st.open_library_folder()
        if name == "entry/reveal":  # show the PDF in Finder / Explorer
            return st.reveal_pdf(body["key"])
        if name == "entries/star":  # {keys: [...], star: bool}: several at once (Unstar all)
            return st.set_star_many(body.get("keys", []), bool(body.get("star", True)))
        if name == "entry/star":
            return st.set_star(body["key"], bool(body.get("star", True)))
        if name == "entry/delete":
            return st.delete_entry(body["key"])
        if name == "entry/attach-tmp":
            p = st._tmp_path(body["pdf_tmp"])
            v = st.attach_file(body["key"], "upload.pdf", p.read_bytes())
            p.unlink(missing_ok=True)
            return v
        if name == "entry/attach":
            return st.attach_file(qs["key"], qs["filename"], raw)
        if name == "entry/remove-file":
            return st.remove_file(body["key"], body["file"])
        if name == "entry/arrange":  # {key, items: [{note: i} | {image: file}, ...]}: notes and images, mixed
            return st.arrange(body["key"], body["items"])
        if name == "entry/reorder":
            return st.reorder_files(body["key"], body["order"])
        if name == "entry/refresh":
            import bibtexparser
            from bibtexparser.model import Field
            lib = bibtexparser.parse_string(body.get("bibtex", ""))
            if len(lib.entries) != 1:
                raise LibraryError("BibTeX must contain exactly one entry")
            e = lib.entries[0]
            doi = e.fields_dict["doi"].value if "doi" in e.fields_dict else ""
            if not doi:
                raise LibraryError("Entry has no DOI")
            r = metadata.from_doi(doi, email)
            have = {k.lower() for k in e.fields_dict}
            added = {k: v for k, v in r["fields"].items() if k.lower() not in have and v}
            for k, v in added.items():
                e.set_field(Field(k, v))
            return {"added": added, "bibtex": st.entry_bibtex(e)}
        if name == "entry/replace-doi":
            # the BibTeX of the DOI's work in place of the entry's: same key, BibGallery's own fields kept
            import bibtexparser
            from bibtexparser.model import Entry, Field
            lib = bibtexparser.parse_string(body.get("bibtex", ""))
            if len(lib.entries) != 1:
                raise LibraryError("BibTeX must contain exactly one entry")
            old = lib.entries[0]
            doi = re.sub(r"(?i)^\s*(?:https?://)?(?:dx\.)?doi\.org/|^\s*doi:\s*", "", body.get("doi", "")).strip()
            if not re.match(r"10\.\d{4,9}/\S+$", doi):
                raise LibraryError("Not a DOI: " + (body.get("doi") or "(empty)"))
            r = metadata.from_doi(doi, email)
            fields = [Field(k, v) for k, v in r["fields"].items() if v and k.lower() not in st.INTERNAL_FIELDS]
            if not any(f.key.lower() == "doi" for f in fields):
                fields.append(Field("doi", doi))
            fields += [f for f in old.fields if f.key.lower() in st.INTERNAL_FIELDS]
            new = Entry(r["entry_type"] or old.entry_type, old.key, fields)
            author, year = metadata.key_parts(r["fields"])
            return {"bibtex": st.entry_bibtex(new), "author_part": author, "year": year, "source": r.get("source", "")}
        if name == "entry/replace-image":
            return st.replace_image(qs["key"], qs["file"], raw)
        if name == "snapshot":
            return st.add_snapshot(qs["pdf"], raw, qs.get("ext", ".jpg"))
        if name == "pdf/save":  # the viewer's annotated PDF, overwriting the library's copy
            return st.save_pdf(qs["pdf"], raw)
        if name == "category/delete-empty":  # {category}: clean-up, refused unless empty
            return st.delete_empty_category(body["category"])
        if name == "category/create":
            return {"name": st.create_category(body["name"])}
        if name == "rebuild":
            st.load_all()
            if exports.static_on(st.settings):
                exports.write_static(st)
            msgs = exports.export_all(st, force=True)
            APP.broadcast({"type": "change", "categories": list(st.categories), "version": st.version})
            return {"messages": msgs}
        if name == "ai/add":  # {items: [{bibtex, category, theme}], allow_duplicates?}: papers added by an AI tool
            return st.add_papers(body.get("items") or [], bool(body.get("allow_duplicates")))
        if name == "ai/update":  # {key, fields?, theme?, category?, entry_type?, add_note?, new_key?, edit_notes?}
            return st.update_paper(body["key"], body.get("fields"), body.get("theme"), body.get("category"),
                                   body.get("entry_type"), body.get("add_note"), body.get("new_key"),
                                   body.get("edit_notes"))
        if name == "pdf/find-oa":  # {bibtex}: an open-access PDF for a paper not saved yet -> {tmp, url, source} | {tmp: null}
            import bibtexparser
            from . import pdffind
            lib = bibtexparser.parse_string(body.get("bibtex", ""))
            if not lib.entries:
                raise LibraryError("No BibTeX entry found")
            r = pdffind.find({k: f.value for k, f in lib.entries[0].fields_dict.items()}, email)
            if not r["data"]:
                return {"tmp": None, "tried": r["tried"], "doi": r["doi"]}
            return {"tmp": st.save_tmp(r["data"]), "url": r["url"], "source": r["source"], "doi": r["doi"]}
        if name in ("entry/find-oa", "ai/find-oa"):  # {key}: an entry without a PDF gets an open-access one
            return st.find_oa_pdf(body["key"])
        if name == "ai/attach":  # {key, path? | url?, replace?}: the entry's PDF, from this computer or the web
            return st.attach_pdf_from(body["key"], body.get("path", ""), body.get("url", ""), bool(body.get("replace")))
        if name == "ai/setup":  # {app: "claude" | "chatgpt", install: bool}: add / remove the MCP server in that app
            import mcp_setup
            try:
                msgs = mcp_setup.setup(body.get("app", ""), bool(body.get("install", True)))
            except ValueError as e:
                raise LibraryError(str(e))
            st.note("AI setup: " + "; ".join(msgs))
            return {"messages": msgs, "status": mcp_setup.status()}
        if name == "pick":  # {kind: "folder" | "target"}: the system's file dialog; {path} or {path: null}
            return {"path": pick_path(body.get("kind", "folder"), body.get("start", ""))}
        if name == "export":
            return {"messages": exports.export_all(st, force=True)}
        if name == "extract-keys":
            return exports.extract_selected(st, body.get("text", ""), body.get("kind", "tex"))
        if name == "settings":
            allowed = set(config.DEFAULTS)
            if "bib_name" in body:
                n = str(body["bib_name"]).strip()
                n = n[:-4] if n.lower().endswith(".bib") else n
                if not n or re.search(r'[\\/:*?"<>|]', n) or n.startswith("."):
                    raise LibraryError("Bib name: not empty, no leading dot, none of / \\ : * ? \" < > |")
                body["bib_name"] = n
            if "exports" in body or "sync_roots" in body:
                body["sync_roots"] = [{"name": str(r.get("name", "")).strip(),
                                       "roots": {m: str(p).strip() for m, p in (r.get("roots") or {}).items() if str(p).strip()}}
                                      for r in body.get("sync_roots", st.settings.get("sync_roots", []))]
                names = [r["name"] for r in body["sync_roots"]]
                if any(not n for n in names) or len(set(names)) != len(names):
                    raise LibraryError("Each sync root needs a name of its own")
                rules = {**st.settings, "sync_roots": body["sync_roots"]}
                for t in body.get("exports", st.settings.get("exports", [])):
                    t["target"] = str(t.get("target", "")).strip()
                    if t.get("root") not in names:
                        t["root"] = ""
                    if not t["root"] and config.is_absolute(t["target"]):  # typed or picked under a root
                        t["root"], t["target"] = config.to_rooted(t["target"], rules)
            if "machines" in body:  # this computer always stays
                body["machines"] = {**{m: n for m, n in body["machines"].items()}, config.MACHINE_ID: config.MACHINE_NAME}
            if "complete_check" in body:
                body["complete_check"] = {k: bool(v) for k, v in body["complete_check"].items() if k in config.DEFAULTS["complete_check"]}
            old_name = exports.bib_name(st.settings)
            new = {**st.settings, **{k: v for k, v in body.items() if k in allowed}}
            config.save(new)
            st.settings = config.load()
            if "complete_check" in body:
                with st.lock:
                    st.dirty |= set(st.categories)  # every page shows the new incomplete marks
            exports.rename_exports(st, old_name)
            if body.get("static_html") and st.writable():  # just turned on: write every page once, in the background
                threading.Thread(target=exports.write_static, args=(st,), daemon=True).start()
            if {"export_internal", "export_abstract", "export_notes"} & set(body) and st.settings.get("auto_export"):  # their fields changed
                exports.export_all(st)
            fulltext.request_sync()  # the indexed categories may have changed
            return st.settings
        if name == "restart":
            return restart()
        if name == "lock/takeover":
            APP.writer = st.heartbeat(force=True)
            APP.broadcast({"type": "status"})
            return {"writable": st.writable()}
        if name == "cleanup/link":  # {path, key, replace_pdf?}
            return st.adopt_file(body["path"], body["key"], bool(body.get("replace_pdf")))
        if name == "cleanup/keep-pdf":  # {key, file}: the entry's one PDF; the others go to .trash
            return st.keep_one_pdf(body["key"], body["file"])
        if name in ("entry/fix-names", "entry/fix-pdf-name"):  # {key}: '<key> <Title>.pdf', '… N.jpg'
            return st.fix_file_names(body["key"])
        if name == "cleanup/trash":
            return st.trash_path(body["path"])
        if name == "cleanup/keep":  # {path, keep: bool}
            return {"kept": st.set_kept(body["path"], bool(body.get("keep", True)))}
        if name == "cleanup/reveal":
            return st.reveal_path(body["path"])
        if name == "cleanup/to-tmp":
            return {"id": st.path_to_tmp(body["path"])}
        if name == "health/flatten-path":  # {key, file}: move the file next to the bib, link it by name
            return st.flatten_path(body["key"], body["file"])
        if name == "health/restore":  # {key, file, trash}: a missing linked file, back from .trash
            return st.restore_from_trash(body["key"], body["file"], body["trash"])
        if name == "health/doi-candidates":  # {key}: Crossref's works for the entry's title, best first
            return st.doi_candidates(body["key"])
        if name == "health/doi":  # {key, doi}: a bare DOI, or "" to remove the field
            return st.set_doi(body["key"], body.get("doi", ""))
        if name == "health/find-abstracts":  # {keys, backup?}: by DOI; not found -> N/A
            return st.find_abstracts(body.get("keys") or [], body.get("backup", True))
        if name == "health/abstract":  # {key, abstract}: "" -> N/A
            return st.set_abstract(body["key"], body.get("abstract", ""))
        if name == "health/odd-chars":  # {key, field}
            return st.strip_odd_chars(body["key"], body["field"])
        if name == "health/rekey":  # {category, key, new_key}: bad or duplicate key
            return st.rekey_in_category(body["category"], body["key"], body["new_key"])
        if name == "health/link":
            return {"linked": st.link_unlinked()}
        raise LibraryError("unknown api " + name)


def _ai_api(name, qs):
    st = APP.store
    if name == "status":
        return fulltext.status(st)
    if name == "setup":  # is BibGallery set up in Claude / ChatGPT (Codex)? (Tools → Settings)
        import mcp_setup  # server/mcp_setup.py (server/ is on sys.path: run.py)
        return mcp_setup.status()
    if name == "overview":
        return fulltext.overview(st)
    if name == "structure":  # every category and theme (not only the indexed ones): where to file new papers
        return st.structure()
    if name == "papers":
        return fulltext.papers(st, qs.get("category"), qs.get("theme"))
    if name == "paper":
        return fulltext.paper(st, qs["key"])
    if name == "search":
        return fulltext.search(st, qs.get("q", ""), qs.get("category"), qs.get("limit", 20))
    if name == "read":
        return fulltext.read(st, qs["key"], qs.get("from", 1), qs.get("to"))
    raise LibraryError("unknown api ai/" + name)


def serve(port=None):
    global APP
    config.register_machine()  # this computer joins the machines list (and old settings move to sync roots)
    APP = App()
    port = port or int(APP.store.settings.get("port", 8765))
    threading.Thread(target=APP.watch_loop, daemon=True).start()
    fulltext.start(APP.store)
    if APP.store.writable() and exports.static_on(APP.store.settings):
        exports.write_static(APP.store)
    for attempt in range(40):  # after a restart the old process may still hold the port briefly
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            if attempt == 39:
                raise
            time.sleep(0.5)
    httpd.daemon_threads = True
    APP.store.note(f"listening on http://127.0.0.1:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


def pick_path(kind: str, start: str = ""):
    """Open the system's dialog on this computer. kind "folder": a folder; "target": a folder or a .bib file."""
    import subprocess
    start = start if start and os.path.isdir(start) else os.path.expanduser("~")
    if config.PLATFORM == "mac":
        js = """
ObjC.import('AppKit');
var app = $.NSApplication.sharedApplication;
app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
app.activateIgnoringOtherApps(true);
var p = $.NSOpenPanel.openPanel;
p.canChooseDirectories = true; p.canChooseFiles = %s; p.allowsMultipleSelection = false;
p.canCreateDirectories = true;
p.message = %s;
p.directoryURL = $.NSURL.fileURLWithPath(%s);
%s
p.runModal == $.NSModalResponseOK ? ObjC.unwrap(p.URL.path) : "";
""" % ("true" if kind == "target" else "false",
       json.dumps("Choose a folder, or an existing .bib file" if kind == "target" else "Choose the folder"),
       json.dumps(start), "p.allowedFileTypes = $(['bib']);" if kind == "target" else "")
        r = subprocess.run(["osascript", "-l", "JavaScript", "-e", js], capture_output=True, text=True)
        out = r.stdout.strip()
        if r.returncode:
            raise LibraryError("Could not open the dialog: " + (r.stderr.strip() or "osascript failed"))
        return out or None
    if config.PLATFORM == "win":
        if kind == "target":  # a file dialog that also takes a folder: "Select this folder" as the name
            ps = ("Add-Type -AssemblyName System.Windows.Forms;$d=New-Object System.Windows.Forms.OpenFileDialog;"
                  "$d.Filter='BibTeX (*.bib)|*.bib|Folder|*.this-folder';$d.CheckFileExists=$false;$d.ValidateNames=$false;"
                  "$d.FileName='Select this folder';$d.InitialDirectory=$env:BG_START;"
                  "if($d.ShowDialog() -eq 'OK'){$f=$d.FileName;if((Split-Path $f -Leaf) -eq 'Select this folder'){Split-Path $f}else{$f}}")
        else:
            ps = ("Add-Type -AssemblyName System.Windows.Forms;$d=New-Object System.Windows.Forms.FolderBrowserDialog;"
                  "$d.SelectedPath=$env:BG_START;if($d.ShowDialog() -eq 'OK'){$d.SelectedPath}")
        r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps], capture_output=True, text=True,
                           env={**os.environ, "BG_START": start})
        return r.stdout.strip() or None
    raise LibraryError("No file dialog on this system: type the path")


def restart():
    """Replace this process with a fresh one running the current code on disk (picks up server edits).
    The code is compiled first, so a syntax error leaves the running service alone."""
    for f in [*Path(__file__).parent.glob("*.py"), Path(ARGV[1])]:
        try:
            compile(f.read_bytes(), str(f), "exec")
        except SyntaxError as e:
            raise LibraryError(f"Not restarting: {f.name} line {e.lineno}: {e.msg}")
    APP.store.note("restarting…")

    def go():
        time.sleep(0.5)  # let the response go out
        for stream in (sys.stdout, sys.stderr):  # None under pythonw.exe (Windows, started hidden at logon)
            if stream is not None:
                stream.flush()
        try:
            if sys.platform == "win32":  # execv on Windows starts a new process and exits this one
                import subprocess
                flags = 0x08000000 | 0x00000200  # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
                kw = dict(cwd=os.getcwd(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, close_fds=True)
                try:  # out of this process's job, if it has one, so the new process outlives this one
                    subprocess.Popen(ARGV, creationflags=flags | 0x01000000, **kw)  # CREATE_BREAKAWAY_FROM_JOB
                except OSError:
                    subprocess.Popen(ARGV, creationflags=flags, **kw)
                os._exit(0)
            os.execv(ARGV[0], ARGV)  # same PID: launchd's KeepAlive does not notice
        except Exception as e:  # noqa: BLE001 -- the old process keeps serving; say why in the log
            APP.store.note(f"! restart failed: {e!r}")

    threading.Thread(target=go, daemon=True).start()
    return {"ok": True, "started": STARTED}

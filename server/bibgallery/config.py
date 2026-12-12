"""Settings: server/settings.json (shared by mac and win through Box)."""

import copy
import json
import platform
import socket
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the repository folder
SERVER_DIR = ROOT / "server"
SETTINGS_FILE = SERVER_DIR / "settings.json"
try:  # the one BibGallery version, kept in extension/manifest.json (semver: major = data format change,
    # minor = new feature, patch = fix); the service, the MCP server and the extension all report it
    VERSION = json.loads((ROOT / "extension" / "manifest.json").read_text(encoding="utf-8"))["version"]
except (OSError, ValueError, KeyError):
    VERSION = "0"
STATE_DIR = SERVER_DIR / "state"  # machine-local caches; gitignored

DEFAULTS = {
    "port": 8765,
    "library_dir": "Library",
    "static_html_dir": "_html",
    # write the static offline galleries (_html/) after each change; off by default: on a large library every
    # change redraws the category's page, the landing page and All Entries
    "static_html": False,
    "crossref_email": "",
    # export path mapping: one cloud drive (Box, Dropbox, ...) mounted at a different folder on each computer.
    # [{"name": "Box", "roots": {<machine id>: "/Users/me/Box"}}]; a target with "root": "Box" is a path
    # relative to that drive, found on each computer through its own root
    "sync_roots": [],
    # the computers seen running this service: {<machine id>: <computer name>}
    "machines": {},
    "auto_export": True,
    # new entries (added on the New-entry page, imported, by the AI, or found in a .bib edited by hand) start starred
    "auto_star_new": True,
    # once a day, ask GitHub whether a newer BibGallery is out (the popup then says so); Tools can check any time
    "check_updates": True,
    # which entry types are checked for completeness (a PDF and a screenshot or note); others never show as
    # incomplete. Groups: see config.type_group
    "complete_check": {"article": True, "inproceedings": True, "chapter": True, "thesis": True,
                       "book": False, "misc": False, "others": False},
    # the merged exports in the library root: <bib_name>.bib (UTF-8) and <bib_name>_latex.bib (LaTeX-encoded)
    "bib_name": "library",
    # {name, source, target, root, enabled}: source "bib" (UTF-8) or "latex"; target a folder or a .bib file,
    # relative to the sync root named by "root", or absolute when root is ""
    "exports": [],
    # also export these fields (else left out of the exports; the library's own bibs keep them);
    # internal: file, star, pending, complete
    "export_internal": False,
    "export_abstract": False,
    "export_notes": False,
    "lock_stale_minutes": 15,
    "bib_backups_keep": 30,
    # "Only my work" filter: an entry is mine if any author matches one of these names (order-free)
    "my_names": [],
    # Library check rules (switches on the check page, all off by default): keys and file names in the Temp
    # category must be strict; entries in Temp / @misc entries must have a PDF (unless marked "no PDF needed")
    "check_temp_strict": False,
    "check_temp_needs_pdf": False,
    "check_misc_needs_pdf": False,
}

PLATFORM = {"Darwin": "mac", "Windows": "win"}.get(platform.system(), "other")


def _machine():
    """Stable identity (hostname changes with the network on macOS)."""
    import os
    import subprocess
    import uuid
    name = os.environ.get("COMPUTERNAME", "")
    if PLATFORM == "mac":
        try:
            name = subprocess.run(["scutil", "--get", "ComputerName"], capture_output=True, text=True).stdout.strip()
        except Exception:
            pass
    name = name or socket.gethostname()
    idf = Path.home() / ".bibgallery_machine_id"
    try:
        mid = idf.read_text().strip()
    except OSError:
        mid = uuid.uuid4().hex[:12]
        try:
            idf.write_text(mid)
        except OSError:
            pass
    return name, mid


MACHINE_NAME, MACHINE_ID = _machine()
HOSTNAME = f"{MACHINE_NAME} [{MACHINE_ID}]"

_lock = threading.Lock()


def load() -> dict:
    data = copy.deepcopy(DEFAULTS)
    if SETTINGS_FILE.exists():
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            data.update(json.load(f))
    return data


def save(data: dict):
    with _lock:
        tmp = SETTINGS_FILE.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        tmp.replace(SETTINGS_FILE)


def library_dir(settings: dict) -> Path:
    p = ROOT / settings.get("library_dir", "Library")  # an absolute path is used as it is
    p.mkdir(parents=True, exist_ok=True)  # a fresh clone: an empty library
    return p


TYPE_GROUPS = {"article": "article", "inproceedings": "inproceedings", "conference": "inproceedings",
               "inbook": "chapter", "incollection": "chapter", "book": "book", "misc": "misc",
               "phdthesis": "thesis", "mastersthesis": "thesis", "masterthesis": "thesis", "thesis": "thesis"}


def type_group(entry_type: str) -> str:
    """The settings group of a BibTeX type: article, inproceedings, chapter, thesis, book, misc or others."""
    return TYPE_GROUPS.get(entry_type.lower(), "others")


def checks_complete(settings: dict, entry_type: str) -> bool:
    groups = {**DEFAULTS["complete_check"], **(settings.get("complete_check") or {})}
    return bool(groups.get(type_group(entry_type)))


def _migrate(data: dict) -> bool:
    """Older settings: box_root {mac, win} becomes the sync root "Box" (filled in for each computer as it
    starts, from its platform's value), and relative export targets point at it."""
    changed = False
    legacy = data.get("box_root") or {}
    if "sync_roots" not in data and any(legacy.values()):
        data["sync_roots"] = [{"name": "Box", "roots": {}}]
        for t in data.get("exports", []):
            if "root" not in t:
                t["root"] = "" if is_absolute(t.get("target", "")) else "Box"
        changed = True
    if legacy.get(PLATFORM):
        for r in data.get("sync_roots", []):
            if r.get("name") == "Box" and MACHINE_ID not in r.setdefault("roots", {}):
                r["roots"][MACHINE_ID] = legacy[PLATFORM]
                changed = True
    return changed


def register_machine():
    """At start: this computer joins the list (and gets its old box_root), saved at once."""
    with _lock:
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8")) if SETTINGS_FILE.exists() else {}
        except (OSError, ValueError):
            return
    changed = _migrate(data)
    machines = data.setdefault("machines", {})
    if machines.get(MACHINE_ID) != MACHINE_NAME:
        machines[MACHINE_ID] = MACHINE_NAME
        changed = True
    if changed:
        save(data)


def is_absolute(p: str) -> bool:
    return p.startswith(("/", "\\")) or (len(p) > 1 and p[1] == ":")


def _norm(p: str) -> str:
    p = str(p).replace("\\", "/").rstrip("/")
    return p.lower() if PLATFORM == "win" or (len(p) > 1 and p[1] == ":") else p


def to_rooted(path: str, settings: dict):
    """An absolute path -> (root name, the rest) when it lies under a sync root of any computer,
    else ("", path)."""
    n = _norm(path)
    for r in settings.get("sync_roots", []):
        for base in (r.get("roots") or {}).values():
            b = _norm(base)
            if b and (n == b or n.startswith(b + "/")):
                return r["name"], path.replace("\\", "/")[len(b) + 1:].rstrip("/")
    return "", path


def resolve_target(t: dict, settings: dict) -> Path:
    """An export target on this computer. Raises ValueError with the reason when it cannot be found."""
    root, target = t.get("root", ""), t.get("target", "")
    if not root:
        if not is_absolute(target):
            raise ValueError("a relative path needs a sync root")
        return Path(target)
    rule = next((r for r in settings.get("sync_roots", []) if r.get("name") == root), None)
    if rule is None:
        raise ValueError(f"no sync root named {root}")
    base = (rule.get("roots") or {}).get(MACHINE_ID)
    if not base:
        raise ValueError(f"{root} has no folder on this computer ({MACHINE_NAME})")
    return Path(base) / target

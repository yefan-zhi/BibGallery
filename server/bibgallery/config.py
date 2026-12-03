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
STATE_DIR = SERVER_DIR / "state"  # machine-local caches; gitignored

DEFAULTS = {
    "port": 8765,
    "library_dir": "Library",
    "static_html_dir": "_html",
    "crossref_email": "",
    # the cloud folder (Box, Dropbox, ...) on each platform: export targets may be relative to it, and links to
    # files written on the other platform are found through it. Personal: set in server/settings.json
    "box_root": {"mac": "", "win": ""},
    "auto_export": True,
    # the merged exports in the library root: <bib_name>.bib (UTF-8) and <bib_name>_latex.bib (LaTeX-encoded)
    "bib_name": "library",
    # source: "bib" (UTF-8) or "latex" (older settings: a file name, "…_latex.bib" = latex); target is relative to box_root
    "exports": [],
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
    return f"{name} [{mid}]"


HOSTNAME = _machine()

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


def box_root(settings: dict) -> Path:
    return Path((settings.get("box_root") or {}).get(PLATFORM) or "")

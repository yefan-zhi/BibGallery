"""Settings: server/settings.json (shared by mac and win through Box)."""

import copy
import json
import platform
import socket
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # YefanBibliographies2/
SERVER_DIR = ROOT / "server"
SETTINGS_FILE = SERVER_DIR / "settings.json"
STATE_DIR = SERVER_DIR / "state"  # machine-local caches; gitignored

DEFAULTS = {
    "port": 8765,
    "library_dir": "Library",
    "static_html_dir": "_html",
    "crossref_email": "",
    "box_root": {
        "mac": "/Users/yefanzhi/Library/CloudStorage/Box-Box",
        "win": "C:/Users/28766/Box",
    },
    "auto_export": True,
    # source: "yefan.bib" (utf8) or "yefan_latex.bib"; target is relative to box_root
    "exports": [],
    "lock_stale_minutes": 15,
    "bib_backups_keep": 30,
    # "Only my work" filter: an entry is mine if any author matches one of these names (order-free)
    "my_names": ["Yefan Zhi"],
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
    p = ROOT / settings.get("library_dir", "Library")
    return p if p.is_dir() else ROOT  # pre-migration fallback: categories at root


def box_root(settings: dict) -> Path:
    return Path(settings["box_root"].get(PLATFORM, ""))

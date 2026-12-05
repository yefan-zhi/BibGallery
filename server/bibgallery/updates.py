"""Update check: is a newer BibGallery on GitHub than the one running here?

The version on GitHub is the "version" in extension/manifest.json on the main branch. The answer is kept in
server/state/update.json, so the automatic check (setting check_updates, on by default) asks GitHub at most
once a day; the Check now button in Tools asks again at once."""

import json
import time
import urllib.request

from . import config

REPO = "https://github.com/yefan-zhi/BibGallery"
MANIFEST_URL = "https://raw.githubusercontent.com/yefan-zhi/BibGallery/main/extension/manifest.json"
EVERY = 24 * 3600
CACHE = config.STATE_DIR / "update.json"


def _tuple(v: str) -> tuple:
    out = []
    for part in str(v).split("."):
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out + [0] * (3 - len(out)))


def newer(latest: str, current: str) -> bool:
    return bool(latest) and _tuple(latest) > _tuple(current)


def _fetch() -> str:
    req = urllib.request.Request(MANIFEST_URL, headers={"User-Agent": "BibGallery/" + config.VERSION,
                                                        "Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))["version"]


def check(settings: dict, force=False) -> dict:
    """{current, latest, newer, checked_at, enabled, repo, error}. Without force: nothing is asked when the
    automatic check is off, and a cached answer younger than a day is reused."""
    enabled = bool(settings.get("check_updates", config.DEFAULTS["check_updates"]))
    try:
        cached = json.loads(CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cached = {}
    if force or (enabled and time.time() - cached.get("checked_at", 0) > EVERY):
        try:
            cached = {"latest": _fetch(), "checked_at": time.time(), "error": ""}
        except Exception as e:  # offline, GitHub down: say so, try again next time
            cached = {**cached, "checked_at": time.time(), "error": f"Could not reach GitHub: {e}"}
        try:
            config.STATE_DIR.mkdir(parents=True, exist_ok=True)
            CACHE.write_text(json.dumps(cached), encoding="utf-8")
        except OSError:
            pass
    latest = cached.get("latest", "")
    return {"current": config.VERSION, "latest": latest, "newer": newer(latest, config.VERSION),
            "checked_at": cached.get("checked_at"), "enabled": enabled, "repo": REPO, "error": cached.get("error", "")}

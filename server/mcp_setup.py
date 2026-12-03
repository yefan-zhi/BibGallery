"""Connect BibGallery to an AI tool, so you can ask it questions about your library (mac and Windows).
The same is behind the "Set up Claude" / "Set up ChatGPT" buttons in Tools → Settings.

    python server/mcp_setup.py                      # show the status and what would be added
    python server/mcp_setup.py --install claude     # Claude Desktop (+ Claude Code, if installed)
    python server/mcp_setup.py --install chatgpt    # ChatGPT Desktop + Codex CLI (one config: ~/.codex/config.toml)
    python server/mcp_setup.py --remove  claude|chatgpt

A config file is copied to <file>.bak before it is changed. The BibGallery service must be running when you ask.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

NAME = "bibgallery"
SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"
PY = sys.executable  # mcp_server.py needs only the standard library: this Python is fine
WIN = os.name == "nt"


# ------------------------------------------------------------------ where each tool keeps its MCP servers
def claude_desktop_config() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Claude/claude_desktop_config.json"
    if WIN:
        return Path(os.environ.get("APPDATA", Path.home() / "AppData/Roaming")) / "Claude/claude_desktop_config.json"
    return Path.home() / ".config/Claude/claude_desktop_config.json"


def codex_config() -> Path:
    return Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "config.toml"


def chatgpt_app():
    """ChatGPT Desktop, if installed (it reads the same ~/.codex/config.toml as the Codex CLI)."""
    if sys.platform == "darwin":
        cands = [Path("/Applications/ChatGPT.app"), Path.home() / "Applications/ChatGPT.app"]
    elif WIN:
        local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        cands = [local / "Programs/ChatGPT", local / "Microsoft/WindowsApps/ChatGPT.exe"]
    else:
        cands = []
    return next((p for p in cands if p.exists()), None)


def find_cli(name: str):
    """A command on PATH, or in the usual install places (the service started at login has a short PATH)."""
    found = shutil.which(name)
    if found:
        return found
    home = Path.home()
    dirs = [home / ".local/bin", home / ".claude/local", Path("/opt/homebrew/bin"), Path("/usr/local/bin"), home / ".npm-global/bin"]
    if WIN:
        dirs += [Path(os.environ.get("APPDATA", "")) / "npm", home / ".local/bin"]
    for d in dirs:
        for f in ([d / f"{name}.cmd", d / f"{name}.exe"] if WIN else [d / name]):
            if f.exists():
                return str(f)
    return None


def _toml_table_re():
    # our table runs from its header to the next table header (or the end of the file)
    return re.compile(rf"^\[mcp_servers\.{NAME}\]\n(?:(?!\[).*\n?)*", re.M)


def toml_block() -> str:
    # literal strings ('…'): Windows backslashes need no escaping
    return f"[mcp_servers.{NAME}]\ncommand = '{PY}'\nargs = ['{SCRIPT}']\n"


def _backup(p: Path):
    if p.exists():
        shutil.copy2(p, p.with_name(p.name + ".bak"))


# ------------------------------------------------------------------ one tool each: returns a line saying what happened
def claude_desktop(install: bool) -> str:
    p = claude_desktop_config()
    if install and not p.parent.exists():
        return "Claude Desktop: Not installed on this computer (download it at claude.ai/download), so not set up."
    raw = p.read_text(encoding="utf-8") if p.exists() else ""
    cfg = json.loads(raw) if raw.strip() else {}
    servers = cfg.setdefault("mcpServers", {})
    if install:
        servers[NAME] = {"command": PY, "args": [str(SCRIPT)]}
    elif NAME in servers:
        del servers[NAME]
    else:
        return "Claude Desktop: Was not set up, nothing to remove."
    _backup(p)
    p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not install:
        return f"Claude Desktop: Removed from {p}."
    return (f"Claude Desktop: Set up in {p}. Quit Claude Desktop completely and open it again; "
            "Settings → Developer then shows bibgallery as running.")


def claude_code(install: bool) -> str:
    exe = find_cli("claude")
    if not exe:
        return "Claude Code CLI: Not installed on this computer, so not set up." if install else "Claude Code CLI: Not installed, nothing to remove."
    subprocess.run([exe, "mcp", "remove", "--scope", "user", NAME], capture_output=True, timeout=60)
    if not install:
        return "Claude Code CLI: Removed."
    r = subprocess.run([exe, "mcp", "add", "--scope", "user", NAME, "--", PY, str(SCRIPT)],
                       capture_output=True, text=True, timeout=60)
    if r.returncode:
        return f"Claude Code CLI: Failed: {(r.stderr or r.stdout).strip()}"
    return ("Claude Code CLI: Set up for all projects (user scope). Start a new claude session; "
            "/mcp then shows bibgallery as connected.")


def codex(install: bool) -> str:
    p = codex_config()
    old = p.read_text(encoding="utf-8") if p.exists() else ""
    had = bool(_toml_table_re().search(old))
    if not install and not had:
        return ["ChatGPT Desktop and Codex CLI: Were not set up, nothing to remove."]
    text = _toml_table_re().sub("", old).rstrip("\n")
    if install:
        text = (text + "\n\n" if text else "") + toml_block()
    _backup(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    if not install:
        return [f"ChatGPT Desktop: Removed from {p}.", "Codex CLI: Removed (it reads the same file)."]
    app = (f"ChatGPT Desktop: Set up in {p}. Quit ChatGPT completely and open it again; "
           "Settings → Plugins → MCPs then shows bibgallery as on." if chatgpt_app() else
           f"ChatGPT Desktop: Not installed on this computer. Set up in {p} anyway, so it works once installed.")
    cli = ("Codex CLI: Set up in the same file. Start a new codex session; /mcp then lists bibgallery." if find_cli("codex") else
           "Codex CLI: Not installed on this computer. Set up in the same file anyway, so it works once installed.")
    return [app, cli]


APPS = {"claude": [claude_desktop, claude_code], "chatgpt": [codex]}


def setup(app: str, install: bool = True) -> list:
    if app not in APPS:
        raise ValueError(f"unknown app {app!r} (claude or chatgpt)")
    out = []
    for fn in APPS[app]:
        try:
            r = fn(install)
            out += r if isinstance(r, list) else [r]
        except Exception as e:  # noqa: BLE001
            out.append(f"{fn.__name__}: Failed: {e}")
    return out


def status() -> dict:
    """Is BibGallery set up in each tool? (and is the tool there at all)"""
    def desktop():
        p = claude_desktop_config()
        try:
            on = NAME in json.loads(p.read_text(encoding="utf-8") or "{}").get("mcpServers", {})
        except (OSError, ValueError):
            on = False
        return {"installed": p.parent.exists(), "configured": on}

    def code():
        p = Path.home() / ".claude.json"
        try:
            on = NAME in json.loads(p.read_text(encoding="utf-8")).get("mcpServers", {})
        except (OSError, ValueError):
            on = False
        return {"installed": bool(find_cli("claude")), "configured": on}

    def cx():
        p = codex_config()
        try:
            on = bool(_toml_table_re().search(p.read_text(encoding="utf-8")))
        except OSError:
            on = False
        return {"installed": bool(find_cli("codex") or chatgpt_app()), "configured": on,
                "desktop": bool(chatgpt_app()), "cli": bool(find_cli("codex"))}

    return {"claude_desktop": desktop(), "claude_code": code(), "codex": cx(),
            "server": str(SCRIPT), "python": PY}


# ------------------------------------------------------------------ command line
def show():
    s = status()
    yn = lambda d: ("set up" if d["configured"] else "not set up") + ("" if d["installed"] else " (app not found)")
    print(f"BibGallery MCP server: {SCRIPT}\nPython: {PY}\n")
    print(f"Claude Desktop:  {yn(s['claude_desktop'])}  — {claude_desktop_config()}")
    print(f"Claude Code:     {yn(s['claude_code'])}")
    print(f"ChatGPT Desktop + Codex CLI: {yn(s['codex'])}  — {codex_config()}\n")
    print("Claude Desktop, inside \"mcpServers\":")
    print(json.dumps({NAME: {"command": PY, "args": [str(SCRIPT)]}}, indent=2))
    print(f"\nCodex config.toml:\n{toml_block()}")
    print("Do it for you: python server/mcp_setup.py --install claude | chatgpt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", choices=APPS, action="append")
    ap.add_argument("--remove", choices=APPS, action="append")
    a = ap.parse_args()
    if not (a.install or a.remove):
        show()
    for app in a.install or []:
        print("\n".join(setup(app, True)))
    for app in a.remove or []:
        print("\n".join(setup(app, False)))

"""BibGallery MCP server: lets an AI tool (Claude Desktop, Claude Code, Codex, any MCP client) answer questions
from your library. The AI tool starts this script and talks to it over stdin/stdout (MCP, JSON-RPC);
the script asks the running BibGallery service (http://127.0.0.1:8765) for the catalog and the PDFs' text.

    python server/mcp_server.py          # started by the AI tool, not by hand
    python server/mcp_setup.py           # shows how to add it to Claude Desktop / Claude Code / Codex

Python standard library only; works the same on mac and Windows.
"""
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

VERSION = "0.1.0"
PROTOCOL = "2025-06-18"
HERE = Path(__file__).resolve().parent


def base_url() -> str:
    if os.environ.get("BIBGALLERY_URL"):
        return os.environ["BIBGALLERY_URL"].rstrip("/")
    port = 8765
    try:
        port = json.loads((HERE / "settings.json").read_text(encoding="utf-8")).get("port", port)
    except (OSError, ValueError):
        pass
    return f"http://127.0.0.1:{port}"


INSTRUCTIONS = """BibGallery is the user's own curated reference library of research papers (PDFs, organised into
categories and themes, with the user's own notes). Use it to answer questions about the research it contains,
e.g. "how is multi-material 3D printing done?" -- questions in plain language, not only keyword searches.

How to answer well:
1. library_overview: which categories and themes are indexed.
2. list_papers (a category, optionally a theme): the catalog -- titles, themes, short abstracts, the user's notes.
   Pick the papers that bear on the question by meaning, not only by exact words; the themes are the user's own
   grouping and are a strong signal.
3. search_fulltext with several phrasings and synonyms (e.g. "multi-material", "functionally graded",
   "co-extrusion") to find relevant passages, including in papers whose title does not say so.
4. read_paper on the relevant pages (abstract, introduction, methods, results) before answering.
5. Answer by synthesising across papers. Cite every claim as [Key, p. N] and give the link to that page.
   Mention the user's notes where relevant. Say plainly when the library does not cover something,
   rather than filling in from general knowledge without saying so.
Answer in the language of the user's question."""

TOOLS = [
    {"name": "library_overview",
     "description": "The categories of the library that can be asked about, with their themes and how many papers are indexed. Start here.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "list_papers",
     "description": "The catalog of a category (or one theme in it): for each paper its key, title, authors, year, venue, theme, a short abstract, the user's notes, and how many pages are indexed.",
     "inputSchema": {"type": "object", "properties": {
         "category": {"type": "string", "description": "Category name from library_overview. Omit for all indexed categories."},
         "theme": {"type": "string", "description": "Only this theme (optional)."}}}},
    {"name": "search_fulltext",
     "description": "Search the full text of the PDFs. Returns matching pages (key, page, snippet, link), best first. Words of 3+ characters; \"quoted phrases\" stay together. Pages with all words come first, then pages with any of them. Run several searches with synonyms.",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string"},
         "category": {"type": "string", "description": "Limit to one category (optional)."},
         "limit": {"type": "integer", "description": "Max pages to return (default 20, max 50)."}},
         "required": ["query"]}},
    {"name": "read_paper",
     "description": "Read the text of a paper's pages (1-based, inclusive). Long ranges are cut; the result says where to continue. Omit the pages to read from the start.",
     "inputSchema": {"type": "object", "properties": {
         "key": {"type": "string", "description": "The paper's citation key, e.g. Zhi-2026-Multi-Material-3DP."},
         "from_page": {"type": "integer"}, "to_page": {"type": "integer"}},
         "required": ["key"]}},
    {"name": "get_paper",
     "description": "Full details of one paper: authors, venue, DOI, the full abstract and keywords, the user's notes, its page count and a link to open its PDF.",
     "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}},
]


class ServiceError(Exception):
    pass


def api(path: str, **params):
    q = urllib.parse.urlencode({k: v for k, v in params.items() if v not in (None, "")})
    url = f"{base_url()}/api/ai/{path}" + (f"?{q}" if q else "")
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode("utf-8")).get("error", str(e))
        except ValueError:
            msg = str(e)
        raise ServiceError(msg)
    except (urllib.error.URLError, OSError) as e:
        raise ServiceError(f"The BibGallery service is not reachable at {base_url()} ({e}). "
                           "Start it (server/start_mac.command or server\\start_win.bat) and try again.")


# ------------------------------------------------------------------ results as readable text for the model
def t_overview(_):
    o = api("overview")
    if not o["categories"]:
        return "The library has no categories yet."
    lines = []
    for c in o["categories"]:
        lines.append(f"## {c['category']}: {c['entries']} papers, {c['indexed']} with indexed full text")
        lines.append("Themes: " + ", ".join(f"{t} ({n})" for t, n in c["themes"]))
    ix = o.get("indexing") or {}
    if ix.get("running"):
        lines.append(f"(Indexing in progress: {ix['done']} of {ix['todo']} PDFs; results may be incomplete.)")
    return "\n".join(lines)


def _paper_line(p, full=False):
    head = f"- **{p['key']}** ({p['year']}) {p['title']}"
    meta = " · ".join(x for x in [p.get("authors", "")[:120], p.get("venue", ""), f"theme {p['theme']}",
                                   "★ starred" if p.get("starred") else "",
                                   f"{p['pages']} pages indexed" if p.get("indexed") else "no indexed PDF"] if x)
    out = [head, f"  {meta}"]
    if p.get("abstract"):
        out.append(f"  Abstract: {p['abstract']}")
    for n in p.get("notes") or []:
        out.append(f"  User's note: {n}")
    return "\n".join(out)


def t_list(a):
    ps = api("papers", category=a.get("category"), theme=a.get("theme"))
    if not ps:
        return "No papers found for that category / theme (see library_overview for the names)."
    return f"{len(ps)} papers:\n" + "\n".join(_paper_line(p) for p in ps)


def t_search(a):
    r = api("search", q=a["query"], category=a.get("category"), limit=a.get("limit"))
    if not r["hits"]:
        return f"No page contains {a['query']!r}. Try other words or synonyms, or browse list_papers."
    return "\n".join(f"- [{h['key']}, p. {h['page']}] {h['title']}\n  …{h['snippet']}…\n  {h['link']}" for h in r["hits"])


def t_read(a):
    r = api("read", key=a["key"], **{"from": a.get("from_page"), "to": a.get("to_page")})
    if r.get("error") and not r["pages"]:
        return f"{a['key']}: {r['error']}"
    parts = [f"# {r['key']}: pages {r['from']}–{r['to']} of {r['pages_total']}  (PDF: {r['link']})"]
    for p in r["pages"]:
        parts.append(f"\n--- page {p['page']} ---\n{p['text'] or '(no text on this page)'}")
    if r["more"]:
        parts.append(f"\n[Cut here: continue with from_page={r['to'] + 1}]")
    return "\n".join(parts)


def t_paper(a):
    p = api("paper", key=a["key"])
    out = [f"# {p['key']}: {p['title']}", f"Authors: {p['authors']}", f"Year: {p['year']} · Venue: {p['venue']}",
           f"Category: {p['category']} · Theme: {p['theme']}" + (" · ★ starred" if p["starred"] else ""),
           f"DOI: {p['doi'] or '—'}", f"PDF: {p['pdf_link'] or 'none'} ({p['pages']} pages indexed)" if p["indexed"] else "PDF: not indexed"]
    if p.get("keywords"):
        out.append(f"Keywords: {p['keywords']}")
    out.append(f"\nAbstract: {p['abstract'] or '(none in the bib)'}")
    for n in p.get("notes") or []:
        out.append(f"\nUser's note: {n}")
    return "\n".join(out)


HANDLERS = {"library_overview": t_overview, "list_papers": t_list, "search_fulltext": t_search,
            "read_paper": t_read, "get_paper": t_paper}


# ------------------------------------------------------------------ MCP over stdio (newline-delimited JSON-RPC 2.0)
def reply(id_, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": id_}
    if error:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle(msg):
    method, id_, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if id_ is None:  # a notification (initialized, cancelled, …): nothing to answer
        return
    if method == "initialize":
        return reply(id_, {"protocolVersion": params.get("protocolVersion") or PROTOCOL,
                           "capabilities": {"tools": {"listChanged": False}},
                           "serverInfo": {"name": "bibgallery", "title": "BibGallery library", "version": VERSION},
                           "instructions": INSTRUCTIONS})
    if method == "ping":
        return reply(id_, {})
    if method == "tools/list":
        return reply(id_, {"tools": TOOLS})
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        fn = HANDLERS.get(name)
        if not fn:
            return reply(id_, error={"code": -32602, "message": f"Unknown tool: {name}"})
        try:
            text, err = fn(args), False
        except ServiceError as e:
            text, err = str(e), True
        except Exception as e:  # noqa: BLE001
            text, err = f"{type(e).__name__}: {e}", True
        return reply(id_, {"content": [{"type": "text", "text": text}], "isError": err})
    if method in ("resources/list", "prompts/list"):
        return reply(id_, {method.split("/")[0]: []})
    reply(id_, error={"code": -32601, "message": f"Method not found: {method}"})


def main():
    for stream in (sys.stdin, sys.stdout):  # Windows consoles default to a legacy code page
        stream.reconfigure(encoding="utf-8", newline="\n") if stream is sys.stdout else stream.reconfigure(encoding="utf-8")
    print(f"bibgallery MCP server {VERSION} -> {base_url()}", file=sys.stderr)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            reply(None, error={"code": -32700, "message": "Parse error"})
            continue
        for m in (msg if isinstance(msg, list) else [msg]):
            handle(m)


if __name__ == "__main__":
    main()

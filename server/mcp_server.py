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

PROTOCOL = "2025-06-18"
HERE = Path(__file__).resolve().parent
try:  # the one BibGallery version: extension/manifest.json
    VERSION = json.loads((HERE.parent / "extension" / "manifest.json").read_text(encoding="utf-8"))["version"]
except (OSError, ValueError, KeyError):
    VERSION = "0"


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
Answer in the language of the user's question.

Adding and editing papers (only when the user asks to):
- library_structure first: every category and its themes, with example titles. File each paper where the user
  would: reuse an existing category and theme when one fits (by meaning; the themes are the user's own grouping),
  and make a new theme (or, rarely, a new category) only when none does. Names are Hyphenated-Title-Case in
  English, like the existing ones (e.g. Origami-Tessellation); a theme is a few words, never a single paper's topic.
- add_papers takes the BibTeX as the user gave it (or as you found it); do not clean it up or rewrite fields:
  BibGallery's own clean-up does that. Keys are made Author-Year-Theme by the library.
- Before adding many papers or making new categories / themes, show the user the plan (paper -> category /
  theme) and wait for a yes, unless they said to go ahead.
- update_paper changes fields, theme, the key itself (new_key), category, type, and the notes: add_note adds
  one, edit_notes rewrites or deletes existing ones by their number (get_paper lists them numbered). Notes are
  the user's own writing: rewrite or delete one only when the user asks, and show them the new text. Tell the
  user afterwards what was added / changed / skipped.

Citation keys (the library's rule):
- Author-Year-Theme[-n], e.g. Smith-2020-Origami-Robots, Van-Der-Waals-2019-Shell, 张-2024-Knitting-2.
- Author: the first author's last name (the editor's when there is no author), ASCII letters only (accents
  dropped: Fernández -> Fernandez), one capitalised word per name word joined by hyphens (van der Waals ->
  Van-Der-Waals, O'Brien -> OBrien); "McDonald" keeps its capitals; an organisation keeps its acronym (ICON);
  Chinese names use the Chinese surname (张三 -> 张, 欧阳修 -> 欧阳). Year: 4 digits, from year (or date).
  Theme: the paper's theme, Hyphenated-Title-Case. -2, -3 ... only when the key is otherwise taken.
- Keys are unique ignoring case. The paper's PDF and images are named after the key ('<key> <Title>.pdf') and
  are renamed along when the key changes.
- get_paper and update_paper show a key check: whether the key matches the rule for the paper's bib (e.g. after
  the author or year was corrected). A key that differs on purpose (a shortened name, an acronym) is fine:
  only fix keys when the user asks, or propose it.
- To change a key: update_paper with theme (gives Author-Year-<theme>, the next free -n) or with new_key (the
  exact key). Changing a key breaks \cite{old key} in the user's LaTeX / Typst: always tell them old -> new.
- attach_pdf gives a paper its PDF, from a file on this computer (e.g. ~/Downloads/x.pdf) or a URL (an open-access
  link, e.g. arXiv's https://arxiv.org/pdf/<id>); its text is then indexed by itself. Only replace a PDF the
  paper already has when the user asks. A paywalled URL fails: ask the user to download it and give the path.
- find_open_access_pdf looks a free copy up by itself (arXiv, OpenAlex, Unpaywall) for papers without a PDF:
  use it after add_papers when the user wants PDFs and gave none."""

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
    {"name": "library_structure",
     "description": "Every category of the library (also those not in the full-text index) with its themes, how many papers each has, and a few example titles. Use it to decide where new papers go.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "add_papers",
     "description": "Add papers to the library. Each item is BibTeX (one or more entries, taken as is, no clean-up needed) with the category and theme to file it under. An existing category / theme is matched ignoring case; a new name creates a new category / theme. Keys become Author-Year-Theme. Papers that look already in the library (same DOI or title) are skipped unless allow_duplicates. No PDF is attached.",
     "inputSchema": {"type": "object", "properties": {
         "items": {"type": "array", "items": {"type": "object", "properties": {
             "bibtex": {"type": "string", "description": "One or more BibTeX entries, all for this category and theme."},
             "category": {"type": "string", "description": "An existing category from library_structure, or a new one (Hyphenated-Title-Case)."},
             "theme": {"type": "string", "description": "An existing theme, or a new one (Hyphenated-Title-Case, a few words)."}},
             "required": ["bibtex", "category", "theme"]}},
         "allow_duplicates": {"type": "boolean", "description": "Add papers even if they look already in the library (default false)."}},
         "required": ["items"]}},
    {"name": "update_paper",
     "description": "Change an existing paper: BibTeX fields (an empty string removes a field), its theme (changes its key to Author-Year-<theme>; files are renamed along), its key itself (new_key: an exact key following the Author-Year-Theme[-n] rule; files are renamed along), its category (moved along with its files; a new name creates the category), its entry type, and/or its notes (add_note adds one; edit_notes rewrites or deletes existing ones by number, as get_paper lists them). BibGallery's own fields (file, star, notes) cannot be set as fields.",
     "inputSchema": {"type": "object", "properties": {
         "key": {"type": "string", "description": "The paper's current citation key."},
         "fields": {"type": "object", "additionalProperties": {"type": "string"},
                    "description": "BibTeX fields to set, e.g. {\"journal\": \"Nature\", \"note\": \"\"}."},
         "theme": {"type": "string", "description": "A new theme: the key becomes Author-Year-<theme>(-n)."},
         "new_key": {"type": "string", "description": "Set the key exactly, e.g. Van-Der-Waals-2019-Shell (not together with theme). Must be Author-Year-Theme[-n] and not taken (ignoring case)."},
         "category": {"type": "string"},
         "entry_type": {"type": "string", "description": "e.g. article, inproceedings, misc."},
         "add_note": {"type": "string", "description": "A note to add to the paper (the user's notes; keep it short). Added after the existing notes and after edit_notes."},
         "edit_notes": {"type": "array", "description": "Rewrite or delete existing notes, numbered from 1 as get_paper lists them (numbers refer to the notes before this call). Only when the user asks.",
                        "items": {"type": "object", "properties": {
                            "note": {"type": "integer", "description": "The note's number (1 = first)."},
                            "text": {"type": "string", "description": "Its new text; an empty string deletes the note."}},
                            "required": ["note", "text"]}}},
         "required": ["key"]}},
    {"name": "attach_pdf",
     "description": "Give a paper its PDF: from a file on this computer (copied into the library; the original stays) or from a URL (downloaded; must be a direct, open link to the PDF). Saved as '<key> <Title>.pdf' in the paper's category folder; its full text is indexed automatically within a minute or so. A paper that already has a PDF keeps it unless replace is true (the old one then goes to .trash).",
     "inputSchema": {"type": "object", "properties": {
         "key": {"type": "string", "description": "The paper's citation key (e.g. from add_papers)."},
         "path": {"type": "string", "description": "A PDF on this computer: absolute path or ~/..."},
         "url": {"type": "string", "description": "A direct link to the PDF, e.g. https://arxiv.org/pdf/2101.00001"},
         "replace": {"type": "boolean", "description": "Replace the paper's current PDF (default false)."}},
         "required": ["key"]}},
    {"name": "find_open_access_pdf",
     "description": "For a paper without a PDF: find a free, legal copy (arXiv, OpenAlex, Unpaywall) and attach it. Says where it came from, or that none was found (then the user can download it with their own access and use attach_pdf).",
     "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}},
    {"name": "get_paper",
     "description": "Full details of one paper: authors, venue, DOI, the full abstract and keywords, the user's notes, its page count, a link to open its PDF, and whether its key follows the key rule.",
     "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}},
]


class ServiceError(Exception):
    pass


def api(path: str, _body=None, **params):
    """GET /api/ai/<path>?params, or with _body a POST of it as JSON."""
    q = urllib.parse.urlencode({k: v for k, v in params.items() if v not in (None, "")})
    url = f"{base_url()}/api/ai/{path}" + (f"?{q}" if q else "")
    req = url if _body is None else urllib.request.Request(
        url, data=json.dumps(_body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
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
    for i, n in enumerate(p.get("notes") or [], 1):
        out.append(f"  User's note {i}: {n}")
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
           f"DOI: {p['doi'] or '—'}", _key_check(p), f"PDF: {p['pdf_link'] or 'none'} ({p['pages']} pages indexed)" if p["indexed"] else "PDF: not indexed"]
    if p.get("keywords"):
        out.append(f"Keywords: {p['keywords']}")
    out.append(f"\nAbstract: {p['abstract'] or '(none in the bib)'}")
    _notes(p, out)
    return "\n".join(out)


def _notes(p, out):
    notes = p.get("notes") or []
    if not notes:
        out.append("\nNotes: none.")
    for i, n in enumerate(notes, 1):
        out.append(f"\nUser's note {i}:\n{n}")


def t_structure(_):
    cats = api("structure")
    if not cats:
        return "The library has no categories yet."
    out = []
    for c in cats:
        out.append(f"## {c['category']} ({c['entries']} papers)")
        for t in c["themes"]:
            ex = "; ".join(x[:90] for x in t["examples"])
            out.append(f"- {t['theme']} ({t['entries']}): e.g. {ex}")
    return "\n".join(out)


def t_add(a):
    r = api("add", {"items": a.get("items") or [], "allow_duplicates": bool(a.get("allow_duplicates"))})
    added = [x for x in r["results"] if x.get("key")]
    out = [f"Added {len(added)} paper(s)."]
    if r["new_categories"]:
        out.append("New categories: " + ", ".join(r["new_categories"]))
    for x in r["results"]:
        if x.get("key"):
            out.append(f"+ {x['key']} -> {x['category']} / {x['theme']}" + (" (new theme)" if x["new_theme"] else "")
                       + f": {x['title']}")
        elif x.get("skipped"):
            out.append(f"- skipped (item {x['item']}) {x['title']}: {x['skipped']}")
        else:
            out.append(f"! item {x['item']}: {x['error']}")
    return "\n".join(out)


def t_update(a):
    body = {k: a[k] for k in ("key", "fields", "theme", "new_key", "category", "entry_type", "add_note", "edit_notes")
            if a.get(k) not in (None, "", [])}
    if "fields" in a and a["fields"]:
        body["fields"] = a["fields"]  # empty values remove fields: keep them
    p = api("update", body)
    head = f"Updated: {p['key']}" + (f" (was {a['key']}: tell the user, their LaTeX / Typst may cite the old key)"
                                     if p["key"] != a["key"] else "")
    out = [f"{head} · {p['category']} / {p['theme']}\n{_key_check(p)}\n\n{p['bibtex']}"]
    if a.get("add_note") or a.get("edit_notes"):
        _notes(p, out)
    return "\n".join(out)


def _key_check(p):
    k = p.get("key_check")
    if not k:
        return ""
    return "Key check: follows the rule." if k["ok"] else f"Key check: {k['why']} (the rule gives {k['rule']})."


def t_attach(a):
    body = {k: a[k] for k in ("key", "path", "url", "replace") if a.get(k) not in (None, "")}
    p = api("attach", body)
    return f"PDF attached to {p['key']}: {p['category']}/{p['pdf']}. Its text will be indexed in the background."


def t_find_oa(a):
    r = api("find-oa", {"key": a["key"]})
    if r["found"]:
        return f"{a['key']}: open-access PDF attached from {r['source']} ({r['url']}) as {r['category']}/{r['pdf']}."
    return f"{a['key']}: {r['why']}."


HANDLERS = {"library_structure": t_structure, "attach_pdf": t_attach, "add_papers": t_add, "update_paper": t_update,
            "library_overview": t_overview, "list_papers": t_list, "search_fulltext": t_search,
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

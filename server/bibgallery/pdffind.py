"""Finding a paper's PDF on the open web: arXiv, then the open-access copies OpenAlex and Unpaywall know of
(publisher OA, preprints, author pages, repositories). Only free, legal copies; nothing behind a login
(that is the browser extension's job, with the user's own access, one paper at a time)."""

import json
import re
import urllib.parse
import time
import urllib.error
import urllib.request

from .util import norm_doi, norm_title, strip_latex

PDF_MAX = 200 * 1024 * 1024
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/126 Safari/537.36")
ARXIV_ID = r"(\d{4}\.\d{4,5}(?:v\d+)?|[a-z-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)"


class NotAPdf(Exception):
    pass


def download(url: str, timeout=60) -> bytes:
    """The PDF at url (redirects followed). Raises NotAPdf when the answer is not a PDF (a landing,
    login or paywall page) or is too large, OSError / URLError when it cannot be fetched."""
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*;q=0.8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read(PDF_MAX + 1)
    if len(data) > PDF_MAX:
        raise NotAPdf("larger than 200 MB")
    if data[:1024].find(b"%PDF") < 0:
        raise NotAPdf("not a PDF (a landing, login or paywall page?)")
    return data


def _json(url: str, timeout=15, retry=True):
    req = urllib.request.Request(url, headers={"User-Agent": "BibGallery (personal reference manager)",
                                               "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        if e.code == 429 and retry and int(e.headers.get("Retry-After") or 2) <= 5:  # a shared pool, busy for a moment
            time.sleep(2)
            return _json(url, timeout, retry=False)
        raise


def arxiv_id(fields: dict) -> str:
    """The arXiv id an entry names (eprint, an arXiv DOI, a URL or a journal / note field), or ""."""
    f = {k.lower(): str(v) for k, v in fields.items() if v}
    if f.get("eprint") and (not f.get("archiveprefix") or f["archiveprefix"].lower() == "arxiv"):
        m = re.search(ARXIV_ID, f["eprint"], re.I)
        if m:
            return m.group(1)
    m = re.match(r"10\.48550/arxiv\." + ARXIV_ID, norm_doi(f.get("doi", "")), re.I)
    if m:
        return m.group(1)
    for k in ("url", "journal", "note", "howpublished", "eprint"):
        m = re.search(r"arxiv(?:\.org/(?:abs|pdf)/|:\s*)" + ARXIV_ID, f.get(k, ""), re.I)
        if m:
            return m.group(1)
    return ""


def candidates(fields: dict, email: str = "", found: dict = None) -> list:
    """[(pdf url, source)] for an entry, best first; no duplicates. A lookup that fails is left out.
    Semantic Scholar (also gives the arXiv id of a published paper), Unpaywall (needs an email address:
    Settings → Crossref email), OpenAlex (rate-limited without a key: last)."""
    f = {k.lower(): str(v) for k, v in fields.items() if v}
    out = []

    def add(u, src):
        if u and u.startswith("http") and u not in [x for x, _ in out]:
            out.append((u, src))

    ax = arxiv_id(f)
    if ax:
        add(f"https://arxiv.org/pdf/{ax}", "arXiv")
    doi = norm_doi(f.get("doi", ""))
    title, year = strip_latex(f.get("title", "")), (f.get("year") or "")[:4]
    q = urllib.parse.quote
    # Semantic Scholar: by DOI, else the paper whose title matches exactly
    try:
        fl = "fields=title,year,openAccessPdf,externalIds"
        if doi:
            p = _json(f"https://api.semanticscholar.org/graph/v1/paper/DOI:{q(doi, safe='/')}?{fl}")
        elif title:
            p = (_json(f"https://api.semanticscholar.org/graph/v1/paper/search/match?query={q(title[:300])}&{fl}")
                 .get("data") or [None])[0]
            if p and (norm_title(p.get("title") or "") != norm_title(title) or (year and str(p.get("year")) != year)):
                p = None
        else:
            p = None
        if p:
            add((p.get("openAccessPdf") or {}).get("url"), "Semantic Scholar")
            ext = p.get("externalIds") or {}
            if ext.get("ArXiv"):
                add(f"https://arxiv.org/pdf/{ext['ArXiv']}", "arXiv")
            doi = doi or norm_doi(ext.get("DOI") or "")
    except Exception:
        pass
    if not doi and title:  # Semantic Scholar busy or without it: Crossref, the same exact title (and year)
        try:
            from .metadata import search_title
            for c in search_title(title, email, rows=3):
                cf = c["fields"]
                if norm_title(cf.get("title", "")) == norm_title(title) and (not year or not cf.get("year") or cf["year"][:4] == year):
                    doi = norm_doi(cf.get("doi", ""))
                    break
        except Exception:
            pass
    if found is not None:
        found["doi"] = doi  # the DOI, also when only the title was given: the publisher's page, for the browser
    if not doi and title and not any(src == "arXiv" for _, src in out):  # no DOI: arXiv by its exact title
        add(arxiv_by_title(title), "arXiv")
    if doi and email:
        try:
            u = _json(f"https://api.unpaywall.org/v2/{q(doi, safe='/')}?email={q(email)}")
            for loc in [u.get("best_oa_location") or {}] + (u.get("oa_locations") or []):
                add(loc.get("url_for_pdf"), "Unpaywall (" + (loc.get("host_type") or "open access") + ")")
        except Exception:
            pass
    if doi:
        try:
            w = _json(f"https://api.openalex.org/works/https://doi.org/{q(doi, safe='/')}"
                      + (f"?mailto={q(email)}" if email else ""), retry=False)
            for loc in [w.get("best_oa_location") or {}] + (w.get("locations") or []):
                add(loc.get("pdf_url"), "OpenAlex (" + ((loc.get("source") or {}).get("display_name") or "open access") + ")")
                m = re.search(r"arxiv\.org/abs/" + ARXIV_ID, loc.get("landing_page_url") or "", re.I)
                if m:
                    add(f"https://arxiv.org/pdf/{m.group(1)}", "arXiv")
        except Exception:
            pass
    return out


def arxiv_by_title(title: str) -> str:
    """The PDF link of the arXiv paper with exactly this title, or ""."""
    import xml.etree.ElementTree as ET
    words = re.sub(r"[^\w\s-]", " ", title).split()
    if not words:
        return ""
    q = urllib.parse.quote("ti:\"" + " ".join(words[:30]) + "\"")
    try:
        req = urllib.request.Request(f"https://export.arxiv.org/api/query?search_query={q}&max_results=5",
                                     headers={"User-Agent": "BibGallery (personal reference manager)"})
        with urllib.request.urlopen(req, timeout=20) as r:
            root = ET.fromstring(r.read())
    except Exception:
        return ""
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for e in root.findall("a:entry", ns):
        if norm_title(e.findtext("a:title", "", ns)) == norm_title(title):
            m = re.search(r"arxiv\.org/abs/" + ARXIV_ID, e.findtext("a:id", "", ns))
            if m:
                return "https://arxiv.org/pdf/" + re.sub(r"v\d+$", "", m.group(1))  # no backslash in an f-string before Python 3.12
    return ""


def find(fields: dict, email: str = "", limit=6) -> dict:
    """The first candidate that really is a PDF: {data, url, source}, or {data: None, tried: [...]}
    (links that did not give a PDF here may still work in the browser: publishers' bot checks)."""
    tried, info = [], {}
    for url, source in candidates(fields, email, info)[:limit]:
        try:
            return {"data": download(url, timeout=45), "url": url, "source": source, "doi": info.get("doi", "")}
        except Exception as e:  # noqa: BLE001: try the next one
            tried.append({"url": url, "source": source, "error": str(e)[:200]})
    return {"data": None, "tried": tried, "doi": info.get("doi", "")}

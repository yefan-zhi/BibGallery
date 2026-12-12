"""Metadata lookup: DOI -> Crossref, arXiv id -> arXiv API, title -> Crossref search."""

import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import bibtexparser

from .util import first_author_lastname, norm_doi

TIMEOUT = 15
TYPE_MAP = {
    "journal-article": "article",
    "proceedings-article": "inproceedings",
    "book": "book",
    "monograph": "book",
    "edited-book": "book",
    "reference-book": "book",
    "book-chapter": "incollection",
    "book-section": "incollection",
    "book-part": "incollection",
    "dissertation": "phdthesis",
    "report": "techreport",
    "posted-content": "misc",
    "dataset": "misc",
}
MONTHS = ["", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"]


class LookupError_(Exception):
    pass


def _get(url, email="", accept="application/json"):
    ua = "BibGallery/1.0 (personal reference manager" + (f"; mailto:{email}" if email else "") + ")"
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept": accept})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read().decode("utf-8", "replace")


def _clean(s):
    s = html.unescape(re.sub(r"<[^>]+>", "", s or ""))
    return re.sub(r"\s+", " ", s).strip()


def _author_list(people):
    out = []
    for p in people or []:
        fam, giv = p.get("family"), p.get("given")
        if fam and giv:
            out.append(f"{fam}, {giv}")
        elif fam or p.get("name"):
            out.append("{" + (fam or p.get("name")) + "}")
    return " and ".join(out)


def crossref_to_fields(m: dict):
    ctype = m.get("type", "")
    etype = TYPE_MAP.get(ctype, "misc")
    f = {}
    title = _clean((m.get("title") or [""])[0])
    sub = _clean((m.get("subtitle") or [""])[0]) if m.get("subtitle") else ""
    f["title"] = f"{title}: {sub}" if sub and sub.lower() not in title.lower() else title
    authors = _author_list(m.get("author")) or _author_list(m.get("editor"))
    if authors:
        f["author"] = authors
    container = _clean((m.get("container-title") or [""])[0])
    if container:
        f["journal" if etype == "article" else "booktitle"] = container
    date = (m.get("published-print") or m.get("published-online") or m.get("issued") or {}).get("date-parts", [[None]])[0]
    if date and date[0]:
        f["year"] = str(date[0])
        if len(date) > 1 and date[1]:
            f["month"] = MONTHS[int(date[1])]
    for src, dst in (("volume", "volume"), ("issue", "number"), ("page", "pages"), ("publisher", "publisher")):
        if m.get(src):
            f[dst] = _clean(str(m[src])).replace("–", "-")
    if etype == "book" and m.get("ISBN"):
        f["isbn"] = m["ISBN"][0]
    if m.get("DOI"):
        f["doi"] = m["DOI"]
    if m.get("URL"):
        f["url"] = m["URL"]
    if m.get("abstract"):
        f["abstract"] = clean_abstract(m["abstract"])
    return etype, f


def clean_abstract(s: str) -> str:
    """An abstract as a bib field: no JATS / HTML tags, no leading "Abstract" heading, no braces (they would
    have to balance in the .bib)."""
    s = re.sub(r"(?is)<(jats:)?title>.*?</(jats:)?title>", " ", s or "")
    s = re.sub(r"(?i)</(jats:)?p>", " ", s)
    s = _clean(s).replace("{", "").replace("}", "")
    return re.sub(r"(?i)^(abstract|summary)\b[\s:.—–-]*", "", s).strip()


def abstract_for_doi(doi: str, email="", crossref=True):
    """A DOI's abstract: Crossref (when the publisher deposited it), then OpenAlex, then Semantic Scholar.
    "" when they answered and have none (closed publishers: Elsevier, Nature, ... often), None when none of
    them could be asked (offline, rate-limited)."""
    doi = norm_doi(doi)
    if not doi:
        return ""
    q = urllib.parse.quote(doi, safe="/")
    mail = urllib.parse.quote(email)
    answered = False

    def ask(url, pick):
        nonlocal answered
        try:
            a = pick(json.loads(_get(url, email)))
            answered = True
            return clean_abstract(a) if a else ""
        except urllib.error.HTTPError as e:
            answered = answered or e.code == 404  # not known there: an answer
        except Exception:
            pass
        return ""

    def inverted(data):  # OpenAlex: {word: [positions]} -> the text
        inv = data.get("abstract_inverted_index") or {}
        return " ".join(w for _, w in sorted((i, w) for w, pos in inv.items() for i in pos))

    a = crossref and ask(f"https://api.crossref.org/works/{q}" + (f"?mailto={mail}" if email else ""),
                         lambda d: d["message"].get("abstract"))
    a = a or ask(f"https://api.openalex.org/works/doi:{q}?select=abstract_inverted_index"
                 + (f"&mailto={mail}" if email else ""), inverted)
    a = a or ask(f"https://api.semanticscholar.org/graph/v1/paper/DOI:{q}?fields=abstract", lambda d: d.get("abstract"))
    return a if a or answered else None


def doi_registered(doi: str, email="") -> bool | None:
    """Whether doi.org knows the DOI (its handle API: responseCode 1 = yes, 100 = no). None: could not tell."""
    try:
        data = json.loads(_get(f"https://doi.org/api/handles/{urllib.parse.quote(doi, safe='/')}", email))
        return data.get("responseCode") == 1
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        return None
    except Exception:
        return None


def from_doi(doi: str, email=""):
    doi = norm_doi(doi)
    try:
        data = json.loads(_get(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
                               + (f"?mailto={urllib.parse.quote(email)}" if email else ""), email))
        etype, f = crossref_to_fields(data["message"])
        if not f.get("abstract"):
            f["abstract"] = abstract_for_doi(doi, email, crossref=False)
        return {"source": "crossref", "entry_type": etype, "fields": {k: v for k, v in f.items() if v}}
    except Exception as e:
        crossref_err = e
    # DataCite / others: DOI content negotiation returns BibTeX
    try:
        bib = _get(f"https://doi.org/{urllib.parse.quote(doi)}", email, accept="application/x-bibtex")
        lib = bibtexparser.parse_string(bib)
        e = lib.entries[0]
        f = {k: _clean(v.value) for k, v in e.fields_dict.items()}
        f.setdefault("doi", doi)
        if not f.get("abstract"):
            f["abstract"] = abstract_for_doi(doi, email, crossref=False)
        f = {k: v for k, v in f.items() if v}
        return {"source": "doi.org", "entry_type": e.entry_type.lower(), "fields": f}
    except Exception as e:
        raise LookupError_(f"DOI {doi}: crossref ({crossref_err}); doi.org ({e})")


def from_arxiv(arxiv_id: str, email=""):
    arxiv_id = re.sub(r"^(arxiv:)", "", arxiv_id.strip(), flags=re.I)
    xml = _get(f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(arxiv_id)}", email,
               accept="application/atom+xml")
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    entry = ET.fromstring(xml).find("a:entry", ns)
    if entry is None or entry.find("a:title", ns) is None:
        raise LookupError_(f"arXiv {arxiv_id} not found")
    authors = []
    for a in entry.findall("a:author/a:name", ns):
        parts = a.text.strip().split()
        authors.append(f"{parts[-1]}, {' '.join(parts[:-1])}" if len(parts) > 1 else a.text.strip())
    doi = entry.find("x:doi", ns)
    if doi is not None and doi.text:
        try:  # prefer the published version
            r = from_doi(doi.text, email)
            r["fields"].setdefault("eprint", arxiv_id)
            return r
        except Exception:
            pass
    base_id = re.sub(r"v\d+$", "", arxiv_id)
    f = {
        "title": _clean(entry.find("a:title", ns).text),
        "author": " and ".join(authors),
        "year": entry.find("a:published", ns).text[:4],
        "eprint": base_id,
        "archiveprefix": "arXiv",
        "primaryclass": (entry.find("x:primary_category", ns).get("term")
                         if entry.find("x:primary_category", ns) is not None else ""),
        "url": f"https://arxiv.org/abs/{base_id}",
        "doi": f"10.48550/arXiv.{base_id}",
        "abstract": clean_abstract(entry.findtext("a:summary", "", ns)),
    }
    return {"source": "arxiv", "entry_type": "misc", "fields": {k: v for k, v in f.items() if v}}


def search_title(title: str, email="", rows=5):
    q = urllib.parse.urlencode({"query.bibliographic": title, "rows": rows,
                                **({"mailto": email} if email else {})})
    data = json.loads(_get(f"https://api.crossref.org/works?{q}", email))
    out = []
    for m in data["message"]["items"]:
        etype, f = crossref_to_fields(m)
        out.append({"source": "crossref-search", "entry_type": etype, "fields": f,
                    "score": m.get("score", 0), "type": m.get("type", "")})
    return out


def search_openalex(title: str, email="", rows=5) -> list:
    """Works OpenAlex finds for a title: [{doi, title, author, year, venue, type}] (Crossref's search misses some
    well-known papers that OpenAlex finds)."""
    q = urllib.parse.urlencode({"search": title, "per-page": rows,
                                "select": "doi,title,publication_year,type,authorships,primary_location",
                                **({"mailto": email} if email else {})})
    data = json.loads(_get(f"https://api.openalex.org/works?{q}", email))
    out = []
    for w in data.get("results") or []:
        names = [(a.get("author") or {}).get("display_name", "") for a in w.get("authorships") or []]
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "")
        out.append({"doi": norm_doi(w.get("doi") or ""), "title": _clean(w.get("title") or ""),
                    "author": names[0] if names else "", "authors": len(names),
                    "year": str(w.get("publication_year") or ""), "venue": src or "", "type": w.get("type", "")})
    return out


def doi_from_pii(pii: str, email=""):
    """An Elsevier PII (ScienceDirect: S2214860424000654) -> its DOI, through Crossref's alternative-id."""
    pii = re.sub(r"[^0-9A-Za-z]", "", pii or "")
    if not pii:
        return ""
    data = json.loads(_get("https://api.crossref.org/works?rows=1&select=DOI&filter=alternative-id:"
                           + urllib.parse.quote(pii), email))
    items = data.get("message", {}).get("items") or []
    return items[0]["DOI"] if items else ""


def lookup(doi="", arxiv="", title="", email="", pii=""):
    """Returns {result, candidates, errors}. result is None when only candidates exist.
    pii: an Elsevier article id from a ScienceDirect URL, used for the DOI when none was found."""
    errors = []
    if not doi and not arxiv and pii:
        try:
            doi = doi_from_pii(pii, email)
        except Exception as e:
            errors.append(f"PII {pii}: {e}")
    if doi:
        try:
            return {"result": from_doi(doi, email), "candidates": [], "errors": errors}
        except Exception as e:
            errors.append(str(e))
    if arxiv:
        try:
            return {"result": from_arxiv(arxiv, email), "candidates": [], "errors": errors}
        except Exception as e:
            errors.append(f"arXiv: {e}")
    if title and len(title) > 8:
        try:
            cands = search_title(title, email)
            return {"result": None, "candidates": cands, "errors": errors}
        except Exception as e:
            errors.append(f"title search: {e}")
    return {"result": None, "candidates": [], "errors": errors or ["nothing to look up"]}


def key_parts(fields: dict):
    # biblatex writes "date = {2021-05-03}" instead of year; editors stand in when there is no author
    year = re.search(r"\d{4}", fields.get("year") or fields.get("date") or "")
    return first_author_lastname(fields.get("author") or fields.get("editor") or ""), year.group(0) if year else ""

"""Pure helpers (moved from the old bib.py; behaviour kept identical)."""

__author__ = "Yefan Zhi"

import re
import unicodedata

import bibtexparser
import bibtexparser.middlewares as bm

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")


class QuickUtils:
    @staticmethod
    def compress_string(string: str, max_length: int = 128) -> str:
        if len(string) <= max_length:
            return string
        return string[: max_length - 18] + " ... " + string[-13:]

    @staticmethod
    def convert_utf8_file_to_latex_file(file_in: str, file_out: str):
        BibUtils.utf8_to_latex_file(file_in, file_out)


class BibUtils:
    @staticmethod
    def analyse_citation_key(string):
        """'Author-2020-Some-Theme-2' -> ('Author', '2020', 'Some-Theme', '-2')."""
        string = string.split("::")[-1]
        match = re.search(r"-(\d{4})-", string)
        if not match:
            return None, None, None, None
        year = match.group()[1:-1]
        index = match.start()
        author = string[:index]
        theme = string[index + len(year) + 2 :]
        if theme.rsplit("-", 1)[-1].isdecimal():
            theme, suffix = theme.rsplit("-", 1)
            suffix = "-" + suffix
        else:
            suffix = ""
        return author, year, theme, suffix

    @staticmethod
    def utf8_to_latex_string(bibtex_string: str) -> str:
        bib_database = bibtexparser.parse_string(
            bibtex_string, append_middleware=[bm.LatexEncodingMiddleware()]
        )
        for entry in bib_database.entries:
            for field in ["url", "eprint", "URL", "EPRINT", "doi", "DOI"]:
                if field in entry:
                    match = re.match(r"\\url\{(.+)\}", entry[field])
                    if match:
                        entry[field] = match.group(1)
            for key, value in entry.items():
                entry[key] = re.sub(r"\\~([a-zA-Z])", r"{\\~\1}", value)
        return (
            bibtexparser.write_string(bib_database)
            .replace(r"\&amp;", r"\&")
            .replace("https://doi.org/", "")
            .replace("\\{", "{")
            .replace("\\}", "}")
        )

    @staticmethod
    def utf8_to_latex_file(file_in: str, file_out: str):
        with open(file_in, "r", encoding="utf-8") as f:
            s = f.read()
        with open(file_out, "w", encoding="utf-8") as out:
            out.write(BibUtils.utf8_to_latex_string(s))

    @staticmethod
    def keys_from_bib_file(file_in: str) -> list:
        with open(file_in, "r", encoding="utf-8") as f:
            library = bibtexparser.parse_string(f.read())
        return sorted({e.key for e in library.entries})

    # ---- citation-key extraction from documents -------------------------
    @staticmethod
    def keys_from_tex_text(tex: str) -> list:
        lines = [re.split(r"(?<!\\)%", line, maxsplit=1)[0] for line in tex.splitlines()]
        tex = "\n".join(lines)
        cite_pattern = re.compile(
            r"\\(?:[A-Za-z@]*cite\*?)\s*(?:\[[^\]]*\]\s*)*\{([^}]*)\}"
        )
        keys = set()
        for m in cite_pattern.finditer(tex):
            for k in m.group(1).split(","):
                k = k.strip()
                if k and ":" not in k:
                    keys.add(k)
        return sorted(keys)

    @staticmethod
    def keys_from_typ_text(typst: str) -> list:
        typst = re.sub(r"/\*.*?\*/", "", typst, flags=re.DOTALL)
        typst = "\n".join(re.split(r"//", line, maxsplit=1)[0] for line in typst.splitlines())
        cite_pattern = re.compile(
            r"(?:@(?P<at>[A-Za-z0-9-]+)(?=$|[\s.,;:!?()\[\]{}\"'])|<(?P<angle>[A-Za-z0-9-]+)>)",
            re.MULTILINE,
        )
        keys = set()
        for m in cite_pattern.finditer(typst):
            k = (m.group(1) or m.group(2) or "").strip()
            if k and ":" not in k:
                keys.add(k)
        return sorted(keys)

    @staticmethod
    def keys_from_tex_file(file_in: str) -> list:
        with open(file_in, "r", encoding="utf-8") as f:
            return BibUtils.keys_from_tex_text(f.read())

    @staticmethod
    def keys_from_typ_file(file_in: str) -> list:
        with open(file_in, "r", encoding="utf-8") as f:
            return BibUtils.keys_from_typ_text(f.read())

    @staticmethod
    def keys_to_bib_string(keys, bib_string: str) -> str:
        library = bibtexparser.parse_string(bib_string)
        keys = set(keys)
        filtered = bibtexparser.Library()
        seen = set()
        for block in library.entries:
            if block.key in keys and block.key not in seen:
                seen.add(block.key)
                filtered.add(block)
        return bibtexparser.write_string(filtered)

    @staticmethod
    def keys_to_bib_file(keys: list, file_in: str, file_out: str):
        with open(file_in, "r", encoding="utf-8") as f:
            s = BibUtils.keys_to_bib_string(keys, f.read())
        with open(file_out, "w", encoding="utf-8") as f:
            f.write(s)


# ---- naming helpers -------------------------------------------------------
def strip_latex(s: str) -> str:
    s = re.sub(r"\\([a-zA-Z])(?![a-zA-Z])", r"\1", s)  # \o -> o, \l -> l
    s = re.sub(r"\\[^a-zA-Z\s]", "", s)  # \~ \' \" \^ ...
    s = re.sub(r"\\[a-zA-Z]+\s*", "", s)  # other commands
    return s.replace("{", "").replace("}", "")


def ascii_letters(s: str) -> str:
    s = unicodedata.normalize("NFKD", strip_latex(s))
    return "".join(c for c in s if c.isascii() and c.isalpha())


def key_author(name: str, keep_caps=False) -> str:
    """Author part of a key: ASCII letters, one word per name word, each capitalised, joined by
    hyphens ('van der Waals' -> 'Van-Der-Waals', 'Nguyen-Van', "People's" -> 'Peoples', 'McDonald'
    stays). An ALL-CAPS word becomes 'Dritsas' unless keep_caps (organisations / acronyms: 'ICON')."""
    s = unicodedata.normalize("NFKD", strip_latex(name or ""))
    # accents go; other non-ASCII letters (ø, ß...) and apostrophes are dropped; anything else separates words
    s = "".join(c for c in s if not unicodedata.combining(c) and not (c.isalpha() and not c.isascii()) and c not in "'’`")
    out = []
    for w in re.split(r"[^A-Za-z]+", s):
        if w:
            out.append(w.capitalize() if len(w) > 1 and w.isupper() and not keep_caps else w[0].upper() + w[1:])
    return "-".join(out)


def first_author_lastname(author: str) -> str:
    """'Balkcom, Devin J. and Mason, M.' -> 'Balkcom';  'Toen Castle and ...' -> 'Castle'."""
    if not author:
        return ""
    first = re.split(r"\s+and\s+", author.strip(), maxsplit=1)[0].strip()
    if "," in first:
        last = first.split(",", 1)[0]
    else:
        # keep a braced group (e.g. {World Health Organization}) intact
        m = re.match(r"^\{(.+)\}$", first)
        if m:
            return key_author(m.group(1), keep_caps=True)  # an organisation: keep its acronyms
        else:
            # "First von Last": the last name starts at the first lower-case word (BibTeX's von part)
            ws = first.split()
            i = next((j for j in range(1, len(ws) - 1) if ws[j][:1].islower()), len(ws) - 1)
            last = " ".join(ws[i:]) if ws else first
    return key_author(last)


def clean_theme(theme: str) -> str:
    theme = re.sub(r"\s+", "-", theme.strip())
    theme = re.sub(r"[^A-Za-z0-9\-]", "", unicodedata.normalize("NFKD", theme))
    return re.sub(r"-{2,}", "-", theme).strip("-")


def to_jpeg(data: bytes, quality=92) -> bytes:
    """Any image -> JPEG bytes (transparency on white; animated: first frame). JPEG data is kept as is."""
    if data[:3] == b"\xff\xd8\xff":
        return data
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.load()
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    out = io.BytesIO()
    im.save(out, "JPEG", quality=quality, optimize=True)
    return out.getvalue()


def safe_filename_title(title: str, max_len: int = 150) -> str:
    """Mimic the JabRef file naming used in this library: drop illegal chars and markup."""
    t = re.sub(r"<[^>]+>", "", title or "")
    t = strip_latex(t)
    t = re.sub(r'[\\/:;*?"<>|\n\r\t]', "", t)  # ':' and ';' also separate the parts of the bib file field
    t = re.sub(r"\s+", " ", t).strip().rstrip(".")
    if len(t) > max_len:
        t = t[:max_len].rsplit(" ", 1)[0]
    return t


def norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", ascii_letters_digits(title).lower())


def ascii_letters_digits(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s or "")
    s = unicodedata.normalize("NFKD", strip_latex(s))
    return "".join(c for c in s if c.isascii() and c.isalnum())


def norm_doi(doi: str) -> str:
    if not doi:
        return ""
    doi = doi.strip().lower()
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", doi)
    return doi.removeprefix("doi:").strip()


def _name_words(name: str) -> frozenset:
    return frozenset(w.lower() for w in re.findall(r"[A-Za-z]+", ascii_letters_digits_spaces(name)))


def ascii_letters_digits_spaces(s: str) -> str:
    s = unicodedata.normalize("NFKD", strip_latex(s or ""))
    return "".join(c if (c.isascii() and c.isalnum()) else " " for c in s)


def author_matches(author: str, my_names) -> bool:
    """'Doe, Jane and ...' or 'Jane Doe and ...' vs ['Jane Doe'] (word sets, order-free)."""
    if not author or not my_names:
        return False
    targets = [_name_words(n) for n in my_names if n.strip()]
    for person in re.split(r"\s+and\s+", author):
        words = _name_words(person)
        if any(t and t <= words for t in targets):
            return True
    return False



_ORD = r"(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth)"
_MEETING = r"(?i)conference|symposium|workshop|meeting|congress|colloquium|proceedings|\bproc\b|catalog"
_JOURNALISH = r"(?i)journal|transactions|\btrans\b|letters|series|review|magazine|materials today|national academy|royal society"
# well-known meetings whose bib entries rarely carry the acronym
_CONF_ALIAS = [
    (r"association for computer.aided design in architecture", "ACADIA"),
    (r"computer.aided architectural design research in asia", "CAADRIA"),
    (r"education and research in computer.aided architectural design in europe", "eCAADe"),
    (r"computer graphics and interactive techniques", "SIGGRAPH"),
    (r"robotic fabrication in architecture", "RobArch"),
    (r"advances in architectural geometry", "AAG"),
    (r"simulation for architecture and urban design", "SimAUD"),
    (r"design modell?ing symposium", "DMS"),
    (r"symposium on computational fabrication", "SCF"),
    (r"symposium on solid modeling", "SM"),
    (r"non.photorealistic animation and rendering", "NPAR"),
    (r"solid freeform fabrication", "SFF"),
    (r"symposium on biomedical imaging", "ISBI"),
    (r"origami (?:in )?science", "OSME"),
    (r"shell and spatial structures", "IASS"),
    (r"^fabricate\b", "FABRICATE"),
]

# Journals: every spelling of one journal (full name, ISO-4 abbreviation "ACM Trans. Graph.", with or
# without "(TOG)") -> one short name, the one the field uses. Patterns run on the cleaned name, any case.
_JOURNAL_ALIAS = [
    (r"^acm trans(?:actions|\.)? (?:on )?graph(?:ics|\.)?(?:\s*\(tog\))?$", "ACM TOG"),
    (r"^ieee trans(?:actions|\.)? (?:on )?vis(?:ualization|\.)? (?:and |& )?comput(?:er|\.)? graph(?:ics|\.)?(?:\s*\(tvcg\))?$", "IEEE TVCG"),
    (r"^acm trans(?:actions|\.)? (?:on )?comput(?:er|\.)?[- ]hum(?:an|\.)? interact(?:ion|\.)?(?:\s*\(tochi\))?$", "ACM TOCHI"),
    (r"^acm trans(?:actions|\.)? (?:on )?math(?:ematical|\.)? softw(?:are|\.)?(?:\s*\(toms\))?$", "ACM TOMS"),
    (r"^proc(?:eedings|\.)? (?:of )?(?:the )?acm (?:on )?comput(?:er|\.)? graph(?:ics|\.)? (?:and )?interact(?:ive|\.)? tech(?:niques|\.)?$", "PACMCGIT"),
    (r"^ieee trans(?:actions|\.)? (?:on )?robot(?:ics|\.)?$", "IEEE T-RO"),
    (r"^ieee robot(?:ics|\.)? (?:and |& )?autom(?:ation|\.)? lett(?:ers|\.)?$", "IEEE RA-L"),
    (r"^(?:the )?int(?:ernational|\.)? j(?:ournal|\.)? (?:of )?robot(?:ics|\.)? res(?:earch|\.)?$", "IJRR"),
    (r"^proc(?:eedings|\.)? (?:of )?(?:the )?nat(?:ional|\.)? acad(?:emy|\.)? (?:of )?sci(?:ences|\.)?(?: of the united states of america| u\.?s\.?a\.?)?$|^pnas$", "PNAS"),
    (r"^j(?:ournal|\.)? (?:of )?(?:the )?int(?:ernational|\.)? assoc(?:iation|\.)? (?:for )?shell (?:and |& )?spat(?:ial|\.)? struct(?:ures|\.)?(?:\s*\(j\.? ?iass\))?$", "J. IASS"),
    (r"^comput(?:er|\.)? graph(?:ics|\.)? forum$|^comput\. graph\. forum$", "Computer Graphics Forum"),
    (r"^prog(?:ress|\.)? (?:in )?addit(?:ive|\.)? manuf(?:acturing|\.)?$", "Progress in Additive Manufacturing"),
    (r"^addit(?:ive|\.)? manuf(?:acturing|\.)?$", "Additive Manufacturing"),
    (r"^3d print(?:ing|\.)? (?:and |& )?addit(?:ive|\.)? manuf(?:acturing|\.)?$", "3D Printing and Additive Manufacturing"),
    (r"^autom(?:ation|\.)? (?:in )?constr(?:uction|\.)?$", "Automation in Construction"),
    (r"^comput(?:er|\.)?[- ]aided des(?:ign|\.)?$", "Computer-Aided Design"),
    (r"^comput(?:er|\.)?[- ]aided geom(?:etric|\.)? des(?:ign|\.)?$", "Computer Aided Geometric Design"),
    (r"^comput(?:ers|\.)? (?:and |& )?graph(?:ics|\.)?$", "Computers & Graphics"),
    (r"^comput(?:er|\.)? methods (?:in )?appl(?:ied|\.)? mech(?:anics|\.)? (?:and )?eng(?:ineering|\.)?$", "Computer Methods in Applied Mechanics and Engineering"),
    (r"^struct(?:ural|\.)? (?:and )?multidiscip(?:linary|\.)? optim(?:ization|\.)?$", "Structural and Multidisciplinary Optimization"),
    (r"^virtual (?:and )?phys(?:ical|\.)? prototyp(?:ing|\.)?$", "Virtual and Physical Prototyping"),
    (r"^nexus netw(?:ork|\.)? j(?:ournal|\.)?$", "Nexus Network Journal"),
    (r"^commun(?:ications|\.)? (?:of )?(?:the )?acm$", "Communications of the ACM"),
    (r"^discrete (?:and |& )?comput(?:ational|\.)? geom(?:etry|\.)?$", "Discrete & Computational Geometry"),
]
_SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "the", "to", "with", "via"}
_ROMAN = re.compile(r"^(?=[MDCLXVI])M*(C[MD]|D?C{0,3})(X[CL]|L?X{0,3})(I[XV]|V?I{0,3})$")


def title_case(name: str) -> str:
    """'Architected structures' / 'Journal Of The International ...' -> one capitalisation, so the
    same venue written twice ends up the same. Only plain words change: a word that is all lower
    case is capitalised (unless it is a small word like 'of'), a capitalised small word is lowered;
    acronyms and mixed case (IEEE, ACM, eCAADe, McGill) stay as they are. The first word and the
    word after ':' always start with a capital."""
    out, first = [], True
    for tok in re.split(r"(\s+)", name):
        if not tok or tok.isspace():
            out.append(tok)
            continue
        low = tok.lower()
        if not first and low in _SMALL_WORDS and tok in (low, low.capitalize()):
            tok = low
        elif tok == low and tok[:1].isalpha():
            tok = tok[:1].upper() + tok[1:]
        out.append(tok)
        first = tok.endswith(":")
    return "".join(out)


def journal_alias(name: str) -> str:
    key = re.sub(r"\s+", " ", name.strip().lower())
    for pat, short in _JOURNAL_ALIAS:
        if re.search(pat, key):
            return short
    return ""


def conference_alias(name: str) -> str:
    """A book / booktitle that is really a known meeting (Fabricate 2020 -> FABRICATE)."""
    t = _drop_year(name)
    for pat, short in _CONF_ALIAS:
        if re.search(pat, t, re.I):
            return short
    return ""
_NOT_ACRO = {"IEEE", "ACM", "SPIE", "IFIP", "AAAI", "SIAM", "THE", "AND", "OF", "ON", "IN"}


def _drop_year(s: str) -> str:
    s = re.sub(r"\s*['’]\d\d\b", "", s)                      # SCG '94
    return re.sub(r"\s*\b(?:19|20)\d\d\b", "", s).strip(" -–:,")


_ORG_WORDS = {"ieee", "acm", "siam", "spie", "ifip", "aaai", "asme", "asce", "eurographics", "usenix"}
_FILLER_WORDS = _SMALL_WORDS | {"proceedings", "proc", "annual"}


def venue_acronyms(name: str) -> set:
    """Initial-letter abbreviations of a venue name, so a search for the short name finds it:
    'Computer-Aided Design' -> cad, 'IEEE International Conference on Robotics and Automation' -> icra
    (and iicra), 'Computer Methods in Applied Mechanics and Engineering' -> cmame. Filler (of, the,
    proceedings, years, ordinals) is skipped; the part before ':' / ' - ' is tried on its own too."""
    name = re.sub(r"\\[a-zA-Z]+|[{}]", " ", name or "").replace("\\&", "&")
    out = set()
    name = re.sub(r"\([^)]*\)", " ", name)  # "(ICRA)" is already searchable as written
    for part in {name, name.split(":")[0], name.split(" - ")[0]}:
        words = [w for w in re.split(r"[^\w]+", part) if w
                 and not re.fullmatch(rf"\d+|\d+(?:st|nd|rd|th)|{_ORD}", w, re.I)
                 and w.lower() not in _FILLER_WORDS]
        for ws in (words, [w for w in words if w.lower() not in _ORG_WORDS]):
            if len(ws) >= 2:
                out.add("".join(w[0] for w in ws).lower())
    return out


def short_venue(s: str, conference: bool | None = None) -> str:
    """Venue line for a card.
    Conferences collapse to their short name (ACADIA, IASS, ICRA...): no year, no theme.
    Journals keep their name, minus filler like a leading year or "arXiv preprint arXiv:...".
    `conference` None = guess from the wording."""
    s = (s or "").replace("\\&", "&")
    s = re.sub(r"\s+", " ", strip_latex(s)).strip(" ,;")
    if not s:
        return ""
    if re.match(r"(?i)arxiv\b", s):
        return "arXiv"
    if conference is None:
        conference = bool(re.search(_MEETING, s)) and not re.search(_JOURNALISH, s)
    if not conference:
        t = _drop_year(s)
        return journal_alias(t) or title_case(t)

    # 1) explicit acronym: "... (ACADIA)", "... - SIGGRAPH '98", "ROBARCH 2018 - ..."
    m = re.search(r"\(([A-Za-z][A-Za-z0-9&'’ -]{1,20})\)\s*$", s)
    if m and sum(c.isupper() for c in m.group(1)) >= 2:
        return _drop_year(m.group(1))
    m = re.search(r"\s[-–]\s+([A-Z][A-Za-z]*[A-Z][A-Za-z]*)\s*(?:['’]\d\d|\d{4})?\s*$", s)
    if m:
        return m.group(1)
    for pat, name in _CONF_ALIAS:
        if re.search(pat, s, re.I):
            return name
    # 2) drop filler words and the theme after ":"
    t = re.sub(r"(?i)^(?:in:?\s+)?(?:the\s+)?(?:projects catalog of the\s+)?(?:proceedings|proc\.?)"
               r"(?:\s+(?:of|from))?(?:\s+the)?\s*", "", s)
    t = _drop_year(re.sub(r"(?i)^the\s+", "", t.split(":")[0].split(" - ")[0]))
    t = re.sub(rf"(?i)\b{_ORD}\s+|\bannual\s+", "", t).strip()
    # 3) an all-caps name inside it (IASS, RILEM, FABRICATE, ROBARCH...)
    for w in re.findall(r"\b[A-Z][A-Z0-9]{2,}\b", t):
        if w not in _NOT_ACRO and not _ROMAN.match(w):  # not a volume number like "XIII"
            return w
    t = re.sub(r"\s+(?=[MDCLXVI]+\b)" r"(?:[MDCLXVI]+)$", "", t)  # "... Materials XIII" -> "... Materials"
    t = journal_alias(t) or title_case(t)
    return (t[:1].upper() + t[1:]) if t else _drop_year(s)

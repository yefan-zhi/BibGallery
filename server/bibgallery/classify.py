"""Where would the user file a new paper? A guess at its category and theme from the entries already in the
library: the paper's title, keywords, abstract and venue against every entry's (TF-IDF, cosine), and the
nearest entries vote. A guess is given only when the vote is clear; otherwise nothing, and the page keeps
its usual default. Pure Python, rebuilt when the library changes (Store.version)."""

import math
import re
import threading
import unicodedata

from .util import BibUtils, strip_latex

STOP = set("""
a an the and or nor but of in on at to for from by with without within into onto over under via using use used
based towards toward through between among against about as is are was were be been being this that these those
it its their our we you they he she his her them us than then so such can could may might will would shall should
do does did done not no new novel study approach method methods paper results result show shows shown present
presents presented propose proposed proposes analysis two three one design designs designed system systems
application applications case also both each other more most many much how what which when where who why all any
some has have had here there well while whose however thus therefore further first second high low large small
toward work works part parts different various several within upon effect effects use uses process processes
""".split())

K = 15          # neighbours that vote
MIN_SIM = 0.08  # below this an entry is no neighbour at all
# a guess only when the vote is clear. Tuned leave-one-out on a real library (605 entries, 13 categories, 170
# themes, half of them with one entry): the category is guessed for ~57 % of entries, ~92 % right; the theme
# for ~11 %, ~84 % right (themes are fine-grained: most papers get no theme guess)
CAT_SHARE, CAT_TOP = 0.55, 0.18
THEME_SHARE, THEME_TOP, THEME_SUPPORT = 0.6, 0.25, 2


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _words(text: str) -> list:
    t = unicodedata.normalize("NFKD", strip_latex(text or "")).lower()
    t = "".join(c for c in t if not unicodedata.combining(c))
    out = [_stem(w) for w in re.findall(r"[a-z][a-z0-9]+|\d+d\b", t) if len(w) > 2 or w.endswith("d")]
    out = [w for w in out if w not in STOP]
    for run in re.findall(r"[一-鿿]+", t):  # Chinese: character pairs
        out += [run[i:i + 2] for i in range(max(1, len(run) - 1))]
    return out


def features(fields: dict) -> dict:
    """{term: count}: title words weigh most, then keywords, then the abstract; title word pairs and the venue
    as terms of their own."""
    f = {k.lower(): v for k, v in fields.items()}
    tf = {}

    def add(terms, w):
        for t in terms:
            tf[t] = tf.get(t, 0) + w
    title = _words(f.get("title", ""))
    add(title, 3)
    add([a + "_" + b for a, b in zip(title, title[1:])], 2)
    add(_words(f.get("keywords", "") + " " + f.get("mesh", "")), 2)
    abstract = f.get("abstract", "")
    if abstract and not abstract.lower().startswith("no abstract"):
        add(_words(abstract), 1)
    venue = re.sub(r"[^a-z0-9]+", " ", strip_latex(f.get("journal") or f.get("booktitle") or "").lower()).strip()
    if venue:
        add(["venue:" + venue], 2)
    return tf


class Index:
    def __init__(self, docs):
        """docs: [(category, theme, key, fields)]"""
        self.meta, vecs = [], []
        df = {}
        self.sizes = {}  # (category, theme) -> entries
        for cat, theme, key, fields in docs:
            self.sizes[(cat, theme)] = self.sizes.get((cat, theme), 0) + 1
            tf = features(fields)
            if not tf:
                continue
            self.meta.append((cat, theme, key))
            vecs.append(tf)
            for t in tf:
                df[t] = df.get(t, 0) + 1
        self.names = Names(self.sizes, docs)
        n = len(vecs)
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self.post = {}  # term -> [(doc, weight)]
        for i, tf in enumerate(vecs):
            v = self._weigh(tf)
            for t, w in v.items():
                self.post.setdefault(t, []).append((i, w))

    def _weigh(self, tf: dict) -> dict:
        v = {t: (1 + math.log(c)) * self.idf.get(t, 0) for t, c in tf.items()}
        norm = math.sqrt(sum(w * w for w in v.values())) or 1
        return {t: w / norm for t, w in v.items() if w}

    def neighbours(self, fields: dict, exclude_key=None, k=K) -> list:
        q = self._weigh({t: c for t, c in features(fields).items() if t in self.idf})
        sims = {}
        for t, w in q.items():
            for i, dw in self.post.get(t, ()):
                sims[i] = sims.get(i, 0) + w * dw
        hits = [(s, i) for i, s in sims.items() if s >= MIN_SIM and self.meta[i][2] != exclude_key]
        hits.sort(reverse=True)
        return [(s, *self.meta[i]) for s, i in hits[:k]]


def _vote(hits):
    score = {}
    for s, name in hits:
        score[name] = score.get(name, 0) + s * s  # the close ones count most
    if not score:
        return None, 0, score
    best = max(score, key=score.get)
    return best, score[best] / sum(score.values()), score


# ---- names: a theme's or category's own name in the paper's title, keywords or abstract
# ("Support-Structure" and "... printed support structures ..."). Words compared as stemmed lower case. A name
# counts as far as the library bears it out: of the entries already there whose text has the name, most must be
# in that theme (category); "3DP-Material" is no sign of the theme just because a title says "material".
NAME_STOP = {"a", "an", "the", "and", "or", "of", "in", "on", "for", "with", "to", "by", "via"}
PRINT_3D = re.compile(r"\b3d[\s-]*print|\b3dp\b|additive(ly)?[\s-]+manufactur", re.I)
NAME_PRECISION = 0.5


def _plain(text: str) -> str:
    t = unicodedata.normalize("NFKD", strip_latex(text or "")).lower()
    return "".join(c for c in t if not unicodedata.combining(c))


def _seq(text: str) -> list:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", _plain(text)) if w not in NAME_STOP]


def _name_parts(name: str):
    """'3DP-Support-Structure' -> (True, ['support', 'structure']): 3DP is any way of saying 3D printing."""
    words = _seq(name.replace("-", " "))
    p3 = bool(words) and words[0] == "3dp"
    return p3, words[1:] if p3 else words


def _has(seq: list, words: list) -> bool:
    n = len(words)
    return n > 0 and any(seq[i:i + n] == words for i in range(len(seq) - n + 1))


def _texts(fields: dict) -> list:
    """[(where, raw, words)]: the title with the keywords, then the abstract"""
    f = {k.lower(): v for k, v in fields.items()}
    abstract = f.get("abstract", "")
    if abstract.lower().startswith("no abstract"):
        abstract = ""
    strong = f.get("title", "") + " . " + f.get("keywords", "")
    return [("title", strong, _seq(strong)), ("abstract", abstract, _seq(abstract))]


def _where(parts, texts):
    """'title', 'abstract' or None: where the name (parts from _name_parts) is"""
    p3, words = parts
    for where, raw, seq in texts:
        if words and _has(seq, words) and (not p3 or PRINT_3D.search(raw)):
            return where
    return None


class Names:
    """Every theme / category name with the entries whose text has it: {name: {where: [(category, theme, key)]}}"""
    def __init__(self, sizes, docs):
        self.parts = {}
        for cat, theme in sizes:
            if cat != "Temp":
                self.parts.setdefault(cat, _name_parts(cat))
                if theme != "Temp":
                    self.parts.setdefault(theme, _name_parts(theme))
        self.parts = {n: p for n, p in self.parts.items() if p[1]}
        self.seen = {n: {"title": [], "abstract": []} for n in self.parts}
        for cat, theme, key, fields in docs:
            texts = _texts(fields)
            for n, p in self.parts.items():
                w = _where(p, texts)
                if w:
                    self.seen[n][w].append((cat, theme, key))

    def precision(self, name, where, belongs, exclude_key=None):
        """(entries with the name there (title: in the title; abstract: anywhere), of them in the theme /
        category) -- the paper itself left out"""
        rows = self.seen[name]["title"] + (self.seen[name]["abstract"] if where == "abstract" else [])
        rows = [r for r in rows if r[2] != exclude_key]
        return len(rows), sum(1 for r in rows if belongs(r))


def name_matches(index: "Index", fields: dict, exclude_key=None) -> list:
    """[(category, theme or None, where, words)] for every theme / category named in the paper that the library
    bears out, the most specific first (more words, title before abstract)."""
    texts, out = _texts(fields), []
    own = next(((c, t) for c, t, k in index.meta if k == exclude_key), None) if exclude_key else None
    names = index.names
    for (cat, theme), n in index.sizes.items():
        if cat == "Temp" or theme == "Temp" or theme not in names.parts or n - ((cat, theme) == own) <= 0:
            continue
        where = _where(names.parts[theme], texts)
        if where:
            out.append((cat, theme, where, len(names.parts[theme][1]),
                        names.precision(theme, where, lambda r: r[0] == cat and r[1] == theme, exclude_key)))
    for cat in {c for c, _ in index.sizes} - {"Temp"}:
        where = cat in names.parts and _where(names.parts[cat], texts)
        if where:
            out.append((cat, None, where, len(names.parts[cat][1]),
                        names.precision(cat, where, lambda r: r[0] == cat, exclude_key)))
    keep = []
    for cat, theme, where, words, (m, m_in) in out:
        # borne out: most entries with the name are in it; or nobody else has it and it is a phrase
        if (m and m_in / m >= NAME_PRECISION) or (not m and words >= 2):
            keep.append((cat, theme, where, words, m_in, m_in / m if m else 0.5))
    return keep


def guess(index: Index, fields: dict, category=None, exclude_key=None) -> dict:
    """{category, theme, similar: [keys], named: {name, where}}; category / theme only when clear. category
    given: the user chose it, only the theme is guessed (within it).
    Two signals: the nearest entries' vote, and a theme's (or category's) own name in the paper's title,
    keywords or abstract. The vote decides when it is clear. A name fills in where it is not: a theme named in
    the paper that some of the similar entries are in too, that the library bears out well, or a name of two
    words or more in the title (leave-one-out on a real library: right about 2 times in 3, against 5 in 6 for
    a clear vote). A name decides the category only when the vote is unsure and it is in the title."""
    if not (fields.get("title") or "").strip():
        return {}
    hits = index.neighbours(fields, exclude_key)
    cat, share, cat_score = _vote([(s, c) for s, c, _, _ in hits])
    top = max((s for s, c, _, _ in hits if c == cat), default=0)
    knn_cat = category or (cat if cat and share >= CAT_SHARE and top >= CAT_TOP else None)
    names = name_matches(index, fields, exclude_key)
    strong = lambda h: h[5] >= 0.7 and h[4] >= 2  # noqa: E731  most entries with the name are in it, 2 or more
    phrase = lambda h: h[2] == "title" and h[3] >= 2  # noqa: E731  a name of two words or more, in the title
    out = {"similar": []}

    final_cat, named_cat = knn_cat, None
    if not knn_cat:  # the vote is unsure: a category (or a theme of one) named in the title, well borne out
        h = next((h for h in names if h[2] == "title" and strong(h)), None)
        if not h:  # or a phrase only one category has as a name
            ph = [h for h in names if phrase(h)]
            h = ph[0] if ph and len({x[0] for x in ph if x[3] == ph[0][3]}) == 1 else None
        if h:
            final_cat, named_cat = h[0], h
    if not final_cat:
        return {}
    if not category:
        out["category"] = final_cat
    inside = [(s, t, k) for s, c, t, k in hits if c == final_cat and t and t != "Temp"]
    theme, share, tscore = _vote([(s, t) for s, t, _ in inside])
    support = [s for s, t, _ in inside if t == theme]
    if theme and share >= THEME_SHARE and max(support, default=0) >= THEME_TOP and len(support) >= THEME_SUPPORT:
        out["theme"] = theme
        out["similar"] = [k for _, t, k in inside if t == theme][:3]
        return out
    total = sum(tscore.values()) or 1
    named = [h for h in names if h[0] == final_cat and h[1]
             and (tscore.get(h[1], 0) / total >= 0.2 or strong(h) or phrase(h))]
    named.sort(key=lambda h: (-h[3], h[2] != "title", -h[5]))
    if named:
        h = named[0]
        out["theme"] = h[1]
        out["named"] = {"name": h[1], "where": h[2]}
        out["similar"] = [k for _, t, k in inside if t == h[1]][:3]
        return out
    if named_cat:
        out["named"] = {"name": named_cat[1] or named_cat[0], "where": named_cat[2]}
        if named_cat[1]:
            out["theme"] = named_cat[1]
    out["similar"] = [k for _, _, k in inside][:3]
    return out


_cache = {"version": None, "index": None}
_lock = threading.Lock()


def library_index(st) -> Index:
    """The index of the whole library, rebuilt after a change (the caller holds st.lock)."""
    with _lock:
        if _cache["version"] != st.version:
            docs = []
            for cat, e in st.all_entries():
                theme = BibUtils.analyse_citation_key(e.key)[2] or "Temp"
                docs.append((cat.name, theme, e.key, {k: f.value for k, f in e.fields_dict.items()}))
            _cache.update(version=st.version, index=Index(docs))
        return _cache["index"]

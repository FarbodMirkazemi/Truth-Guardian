"""Text utilities: offset-preserving sentence splitting, tokenisation, stopwords."""
from __future__ import annotations

import re
from typing import List, Tuple

Span = Tuple[int, int]

_ABBR = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "no", "inc", "ltd",
    "co", "corp", "u.s", "u.k", "u.n", "a.m", "p.m", "mt", "ft", "gen", "sen", "rep", "gov", "lt", "col",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "approx", "dept",
    "ave", "blvd", "rd", "ste", "fig", "al",
}
_BOUNDARY = re.compile(r'([.!?]+["\'\)\]\u201d\u2019]*)(\s+)')
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d{1,2}[.)])\s+")
_START_OK = re.compile(r'["\'\(\[\u201c\u2018]?[A-Z0-9$]')


def _split_line(line: str, base: int) -> List[Span]:
    lead = len(line) - len(line.lstrip())
    m = _BULLET.match(line)
    if m:
        lead = m.end()
    body = line[lead:].rstrip()
    if not body:
        return []
    spans, start = [], 0
    for m in _BOUNDARY.finditer(body):
        end = m.end(1)
        nxt = body[m.end():m.end() + 2]
        if not nxt or not _START_OK.match(nxt):
            continue
        prev = body[start:m.start(1)].split()
        last = prev[-1].lower().strip("\"'()[]") if prev else ""
        if m.group(1).startswith(".") and (last in _ABBR or re.fullmatch(r"[a-z]", last) or re.fullmatch(r"(?:[a-z]\.)+[a-z]?", last)):
            continue
        spans.append((base + lead + start, base + lead + end))
        start = m.end()
    spans.append((base + lead + start, base + lead + len(body)))
    return [s for s in spans if s[1] > s[0]]


def split_sentences(text: str) -> List[Span]:
    """Sentence char-spans (start, end) in `text`. Newlines always end a unit; list markers are skipped."""
    out: List[Span] = []
    for m in re.finditer(r"[^\n]+", text):
        out.extend(_split_line(m.group(), m.start()))
    return out


def split_semicolons(text: str, spans: List[Span], min_words: int) -> List[Span]:
    """Split sentence spans at ';' when both halves are long enough to be a standalone claim."""
    out: List[Span] = []
    for s, e in spans:
        seg, cut, parts = text[s:e], 0, []
        for m in re.finditer(r";\s+", seg):
            left, right = seg[cut:m.start()], seg[m.end():]
            if len(left.split()) >= min_words and len(right.split()) >= min_words:
                parts.append((s + cut, s + m.start() + 0))
                cut = m.end()
        parts.append((s + cut, e))
        out.extend(p for p in parts if p[1] > p[0])
    return out


class SpacySplitter:
    """Optional spaCy-based sentence splitter (falls back silently if spaCy/model is missing)."""

    def __init__(self, model: str = "en_core_web_sm"):
        self.nlp = None
        try:
            import spacy
            self.nlp = spacy.load(model, disable=["ner", "lemmatizer"])
        except Exception:
            self.nlp = None

    @property
    def available(self) -> bool:
        return self.nlp is not None

    def __call__(self, text: str) -> List[Span]:
        doc = self.nlp(text)
        out = []
        for s in doc.sents:
            seg = text[s.start_char:s.end_char]
            lead = len(seg) - len(seg.lstrip())
            seg_r = seg.rstrip()
            if seg_r.strip():
                out.append((s.start_char + lead, s.start_char + len(seg_r)))
        return out


# ------------------------------------------------------------------ tokenisation (retrieval)
STOPWORDS = frozenset("""a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more most my myself no nor not of off on once only or other
our ours ourselves out over own s same she should so some such t than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where which while who whom why will with would you
your yours yourself yourselves based given provided according passage passages""".split())

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def tokenize(text: str, remove_stopwords: bool = True, stem: bool = True) -> List[str]:
    """Lower-case word/number tokens; splits CamelCase keys ('RestaurantsReservations' -> restaurants reservations)."""
    toks = _TOKEN.findall(_CAMEL.sub(" ", text).lower())
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return [_stem(t) for t in toks] if stem else toks


def count_words(text: str) -> int:
    return len(text.split())

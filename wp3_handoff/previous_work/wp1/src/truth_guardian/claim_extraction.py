"""D04 - Claim extraction: split an AI answer into independent, checkable claims (with char offsets),
and (for labelled data) derive claim-level labels from the gold hallucination spans.

Design notes
 * Claim = one sentence (optionally split at ';'). Offsets always refer to the cleaned answer, so a claim can be
   highlighted in the UI (Person 4) and matched with gold spans (training/evaluation).
 * LLM answers contain "non-claims" (headings, 'Based on the passages, here are...:', refusals, questions). They are KEPT
   but flagged is_checkable=False + reason, so downstream code can ignore them without losing alignment.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional

from .cleaning import CONFLICT, BASELESS, span_kind
from .config import Settings
from .schema import Claim, SUPPORTED, UNSUPPORTED, CONTRADICTED
from .text_utils import SpacySplitter, split_semicolons, split_sentences

_INTRO = re.compile(r"^(sure|certainly|of course|okay|ok|here('s| is| are)|below (is|are)|based on (the )?(given|provided|above)|"
                    r"according to (the )?(given|provided) (passages|information|data)|overview|summary|answer|output)\b[^.!?]*[:]\s*$", re.I)
_CHATTER = re.compile(r"\b(i hope (this|that) helps|let me know if|feel free to (ask|reach)|is there anything else|"
                      r"happy to help|as an ai (language )?model)\b", re.I)
_MARKER = re.compile(r"^\(?\[?(passage|document|doc|source|article)s?\s*\d+(\s*(,|and|&)\s*\d+)*\]?\)?[.:]?$", re.I)
_REFUSAL = re.compile(r"(unable to answer|cannot answer|can't answer|not possible to answer|cannot be answered|"
                      r"(no|not enough|insufficient) (relevant )?information (is |was )?(provided|available|given|in the)|"
                      r"i('m| am) sorry,? (but )?i (cannot|can't|am unable)|awaiting further instructions)", re.I)


def non_checkable_reason(text: str, min_words: int) -> str:
    """'' if the text looks like a verifiable claim, otherwise a short reason code."""
    t = text.strip()
    n = len(re.findall(r"[A-Za-z0-9]+", t))
    if _MARKER.match(t):
        return "citation_marker"        # '(Passage 2)' - never a claim, even if a long gold span happens to cover it
    if not re.search(r"\w", t):
        return "empty"
    if re.fullmatch(r"(sure|thanks|thank you|hello|hi|yes|no)[.!]?", t, re.I):
        return "chatter"
    if re.match(r"^(I think|I believe|in my opinion|hopefully|please)\b", t, re.I):
        return "subjective_or_directive"
    if t.endswith("?"):
        return "question"
    if _REFUSAL.search(t):
        return "refusal"
    if _INTRO.match(t) or (t.endswith(":") and n <= 25):
        return "intro_or_heading"
    if _CHATTER.search(t):
        return "chatter"
    return ""


# Conservative finite-predicate decomposition; unresolved structures are retained and flagged.
_VERB = r"(?:is|are|was|were|has|have|had|offers?|closes?|opens?|serves?|accepts?|provides?|costs?|contains?|includes?|supports?|lacks?|does|do|did|can|will|won't|cannot|sells?|located|founded|completed)"
_PRED = re.compile(r"\b" + _VERB + r"\b", re.I)

def extract_claims(answer: str, sample_id: str, cfg: Settings, spacy_splitter=None) -> List[Claim]:
    if not isinstance(answer, str): raise TypeError("answer must be text")
    spans = split_semicolons(answer, split_sentences(answer), 1)
    claims = []
    for a, b in spans:
        sentence = answer[a:b]
        first = _PRED.search(sentence)
        subject_end = a + first.start() if first else a
        # Boundaries only when the right segment starts a predicate or explicit subject+predicate.
        cuts = []
        for m in re.finditer(r",\s*(?:and\s+|but\s+)?|\s+(?:and|but)\s+", sentence):
            if first is None or m.start() < first.end():
                continue  # coordinated subjects and named entities are not separate assertions
            right = sentence[m.end():]
            pred = _PRED.search(right)
            if pred and (pred.start()==0 or (re.match(r"[A-Z]|(?:the|a|an|it|he|she|they)\b",right) and len(right[:pred.start()].split()) <= 5)):
                cuts.append((a+m.start(),a+m.end(),pred.start()==0))
        # Negation scope cannot safely be distributed over coordination.
        uncertainty = []
        if cuts and re.search(r"\b(not|never|neither|nor|cannot)\b|n't",sentence,re.I):
            cuts=[];uncertainty.append('negation_scope_requires_review')
        start=a; shared=False
        parts=[]
        for left,right,is_shared in cuts:
            parts.append((start,left,shared));start=right;shared=is_shared
        parts.append((start,b,shared))
        for x,y,shared in parts:
            while x<y and answer[x].isspace():x+=1
            while y>x and answer[y-1].isspace():y-=1
            if x==y:continue
            text=answer[x:y]; mapped=[{'start':x,'end':y,'text':text}]
            ctx=text; flags=list(uncertainty)
            if shared and subject_end>a:
                subject=answer[a:subject_end].strip()
                sx=a;sy=a+len(answer[a:subject_end].rstrip())
                mapped.insert(0,{'start':sx,'end':sy,'text':answer[sx:sy]})
                ctx=subject+' '+text
            if re.match(r"^(it|he|she|they|this|that|these|those|its|their)\b",ctx,re.I):flags.append('unresolved_reference')
            if re.search(r"\b(and|or|but|which|who|while)\b",ctx,re.I):flags.append('possible_non_atomic')
            if not _PRED.search(ctx):flags.append('fragment_or_unrecognized_predicate')
            if not re.search(r"[A-Za-z]",ctx):flags.append('non_english_or_fragment')
            why=non_checkable_reason(text,cfg.min_claim_words)
            i=len(claims)
            claims.append(Claim(f'{sample_id}_c{i}',sample_id,i,text,x,y,not bool(why),why,mapped,' '.join(ctx.split()),ctx,flags))
    return claims


# ------------------------------------------------------------------ claim-level labels from gold spans
def _overlaps(a: int, b: int, s: dict) -> bool:
    return min(b, int(s["end"])) - max(a, int(s["start"])) > 0


def label_claims(claims: Iterable[Claim], spans: list[dict]) -> list[dict]:
    """OFFLINE ONLY. Weak annotation overlap; never modifies operational fields."""
    out=[]
    for c in claims:
        source=c.source_spans or [{'start':c.start,'end':c.end}]
        hit=[s for s in spans if any(_overlaps(p['start'],p['end'],s) for p in source)]
        categories=set()
        for s in hit:
            t=str(s.get('label_type','')).lower()
            categories.add('conflict' if 'conflict' in t else 'baseless' if 'baseless' in t else 'unknown')
        weak = None if not c.is_checkable else 'mixed' if len(categories)>1 else 'contradicted' if categories=={'conflict'} else 'unsupported' if categories=={'baseless'} else 'uncertain' if categories else 'unannotated'
        rec=c.to_dict()
        rec.update(claim_label=weak, claim_is_hallucinated=None if weak in (None,'unannotated','uncertain') else int(bool(hit)),
                   label_provenance='ragtruth_span_overlap_weak_v2', validated_claim_verdict=None,
                   evidence_relevance_labels=None,nli_labels=None,spans=hit,span_types=[s.get('label_type') for s in hit],
                   n_gold_spans=len(hit),annotation_disagreement=bool(hit and not c.is_checkable),
                   has_implicit_true=any(s.get('implicit_true') for s in hit),has_due_to_null=any(s.get('due_to_null') for s in hit))
        out.append(rec)
    return out


def span_coverage(claims: list[Claim], spans: list[dict]) -> tuple[int, int]:
    """(# gold spans overlapping >=1 claim, # gold spans) - sanity check of the claim segmentation."""
    cov = sum(1 for s in spans if any(_overlaps(c.start, c.end, s) for c in claims))
    return cov, len(spans)

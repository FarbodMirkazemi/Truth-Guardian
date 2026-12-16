"""D03 - Document processing: split the retrieved context into retrievable chunks.

Three context layouts exist in RAGTruth, so chunking is task-aware:
  QA        -> several passages separated by blank lines      -> one chunk per passage (long ones windowed)
  Summary   -> one long news article                          -> sliding window of sentences
  Data2txt  -> python-dict repr of a Yelp business + reviews   -> fact chunks (profile / hours / each attribute / each review)
Unknown layouts fall back to the QA logic (paragraphs -> sentence windows).
"""
from __future__ import annotations

import ast
import json
import re
from typing import List, Optional

from .config import Settings
from .schema import Chunk
from .text_utils import split_sentences


# ------------------------------------------------------------------ generic window chunker
def _windows(text: str, sents: list, base: int, max_words: int, overlap: int) -> list[tuple[int, int]]:
    """Greedy sentence packing -> list of (start, end) char spans (absolute = base + local)."""
    out, cur, new_since_emit = [], [], 0
    for s, e in sents:
        w = len(text[s:e].split())
        cur_w = sum(len(text[a:b].split()) for a, b in cur)
        if cur and cur_w + w > max_words and new_since_emit > 0:
            out.append((base + cur[0][0], base + cur[-1][1]))
            cur = cur[-overlap:] if overlap > 0 else []
            new_since_emit = 0
        cur.append((s, e))
        new_since_emit += 1
    if cur and new_since_emit > 0:
        out.append((base + cur[0][0], base + cur[-1][1]))
    return out


def _chunk_plain(text: str, offset: int, max_words: int, overlap: int) -> list[tuple[int, int]]:
    if len(text.split()) <= max_words:
        s = len(text) - len(text.lstrip())
        return [(offset + s, offset + len(text.rstrip()))] if text.strip() else []
    return _windows(text, split_sentences(text), offset, max_words, overlap)


# ------------------------------------------------------------------ Data2txt
def parse_structured_context(ctx: str) -> Optional[dict]:
    """Extract the business dict from a Data2txt context ('{...}\\nOverview:')."""
    i, j = ctx.find("{"), ctx.rfind("}")
    if i < 0 or j <= i:
        return None
    blob = ctx[i:j + 1]
    for loader in (ast.literal_eval, json.loads):
        try:
            obj = loader(blob)
            return obj if isinstance(obj, dict) else None
        except Exception:
            continue
    return None


def _fmt(v) -> str:
    if isinstance(v, dict):
        return ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items())
    return str(v)


def _data2txt_chunks(d: dict, sample_id: str, cfg: Settings) -> list[Chunk]:
    pieces: list[tuple[str, str]] = []   # (section, text)
    scalars = {k: v for k, v in d.items() if k not in ("hours", "attributes", "review_info") and not isinstance(v, (dict, list))}
    if scalars:
        pieces.append(("profile", ". ".join(f"{k}: {v}" for k, v in scalars.items()) + "."))
    if isinstance(d.get("hours"), dict) and d["hours"]:
        pieces.append(("hours", "Opening hours: " + "; ".join(f"{k} {v}" for k, v in d["hours"].items()) + "."))
    if isinstance(d.get("attributes"), dict):
        for k, v in d["attributes"].items():
            pieces.append((f"attribute:{k}", f"Attribute {k}: {_fmt(v)}"))
    for i, rv in enumerate(d.get("review_info") or []):
        if not isinstance(rv, dict):
            continue
        head = f"Review {i + 1} ({rv.get('review_stars', '?')} stars, {str(rv.get('review_date', ''))[:10]}): "
        body = str(rv.get("review_text", "")).strip()
        if len(body.split()) <= cfg.chunk_max_words:
            pieces.append((f"review:{i + 1}", head + body))
        else:
            for a, b in _chunk_plain(body, 0, cfg.chunk_max_words, cfg.chunk_overlap_sentences):
                pieces.append((f"review:{i + 1}", head + body[a:b]))
    return [Chunk(f"{sample_id}_d0_k{k}", sample_id, 0, t, None, None, sec, len(t.split())) for k, (sec, t) in enumerate(pieces)]


# ------------------------------------------------------------------ public API
def infer_task_type(context: str, question: str = "") -> str:
    d = parse_structured_context(context)
    if d is not None and ({"review_info", "attributes", "name"} & set(d)):
        return "Data2txt"
    if re.search(r"summar", question or "", re.I):
        return "Summary"
    return "QA"


def _legacy_chunk_context(context: str, sample_id: str, task_type: str | None, cfg: Settings, question: str = "") -> List[Chunk]:
    """Split one context into Chunk objects (offsets refer to the *cleaned* context string)."""
    tt = task_type if task_type in ("QA", "Summary", "Data2txt") else infer_task_type(context, question)
    chunks: list[Chunk] = []
    if tt == "Data2txt":
        d = parse_structured_context(context)
        if d is not None:
            return _data2txt_chunks(d, sample_id, cfg)
        tt = "QA"  # parsing failed -> generic fallback
    if tt == "Summary":
        spans = [(a, b, 0) for a, b in _chunk_plain(context, 0, cfg.chunk_max_words, cfg.chunk_overlap_sentences)]
    else:  # QA / generic: one passage per blank-line separated block
        spans = []
        for doc_id, m in enumerate(re.finditer(r"\S[\s\S]*?(?=\n\s*\n|\Z)", context)):
            for a, b in _chunk_plain(m.group(), m.start(), cfg.chunk_max_words, cfg.chunk_overlap_sentences):
                spans.append((a, b, doc_id))
    for k, (a, b, doc_id) in enumerate(spans):
        t = context[a:b]
        chunks.append(Chunk(f"{sample_id}_d{doc_id}_k{k}", sample_id, doc_id, t, a, b,
                            "passage" if tt != "Summary" else "text", len(t.split())))
    return chunks


def chunk_context(context: str, sample_id: str, task_type: str | None, cfg: Settings, question: str = "") -> List[Chunk]:
    """Preserve original offsets; enforce tokenizer budget after sentence/structured packing."""
    import hashlib
    from .tokenization import count_tokens, split_budget
    if not isinstance(context,str): raise TypeError('context must be text')
    if not context.strip(): return []
    if not 2 < cfg.chunk_max_tokens <= 256: raise ValueError('encoder chunk budget must be 3..256')
    out=[]
    seen_text={}
    for parent in _legacy_chunk_context(context,sample_id,task_type,cfg,question):
        spans=[(0,len(parent.text))] if count_tokens(parent.text)<=cfg.chunk_max_tokens else list(split_budget(parent.text,cfg.chunk_max_tokens,cfg.chunk_overlap_tokens))
        for a,b in spans:
            text=parent.text[a:b]; start=None if parent.start is None else parent.start+a
            sec=parent.section
            path=('attributes.'+sec.split(':',1)[1] if sec.startswith('attribute:') else 'review_info['+str(int(sec.split(':')[1])-1)+']' if sec.startswith('review:') else sec) if parent.start is None else ''
            provenance={'context_sha256':hashlib.sha256(context.encode()).hexdigest(),'representation':'structured_rendering' if parent.start is None else 'original_substring','parent_chunk_id':parent.chunk_id,'rendered_start':a,'rendered_end':b,'token_budget':cfg.chunk_max_tokens,'duplicate_of':seen_text.get(text)}
            if parent.start is None and sec=='profile':
                obj=parse_structured_context(context) or {}
                provenance['field_paths']=[k for k,v in obj.items() if k not in ('hours','attributes','review_info') and not isinstance(v,(dict,list))]
            cid=f'{sample_id}_d{parent.doc_id}_k{len(out)}';seen_text.setdefault(text,cid)
            out.append(Chunk(cid,sample_id,parent.doc_id,text,start,None if start is None else start+len(text),sec,len(text.split()),count_tokens(text),str(parent.doc_id),path,provenance))
    return out

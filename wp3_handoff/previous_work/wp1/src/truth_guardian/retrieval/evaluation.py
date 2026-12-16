"""D06 - Retrieval evaluation: Recall@K / Hit@K / MRR of the retrieved evidence.

Gold evidence
-------------
RAGTruth annotators wrote, for most *conflict* spans, the original source sentence in `meta`
("Original: ... / AIGC: ..."). We use it as a **proxy gold evidence**:
    gold chunk(s) = chunk(s) of the same sample whose content-token containment of the 'Original' text is the highest
                    (and >= gold_min_containment).
Only claims with such a span are evaluable (hallucinated-by-conflict claims). Caveats (reported in the README):
  * the gold is found lexically, so it slightly favours lexical retrievers (BM25) over dense ones;
  * claims that are *supported* or *baseless* have no annotated evidence, so they are not part of this metric.
"""
from __future__ import annotations

import re
from math import comb
from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np

from ..text_utils import tokenize

_HDR = re.compile(r"^\s*(evident|subtle)?\s*conflict\s*:?\s*$", re.I)
_GEN = re.compile(r"^\s*(generated|aigc|ai generated|output)\s*:", re.I)


def extract_original(meta: str | None) -> str:
    """Pull the 'Original' evidence text out of an annotator note ('' if not present)."""
    if not meta or "conflict" not in meta.lower():
        return ""
    lines = []
    for ln in meta.splitlines():
        if _GEN.match(ln):
            break
        if _HDR.match(ln) or not ln.strip():
            continue
        lines.append(re.sub(r"^\s*original\s*:\s*", "", ln, flags=re.I))
    text = " ".join(lines)
    # annotators sometimes continue on the same line: 'Original text. Generative: model text'
    text = re.split(r"\b(?:generative|generated|aigc|ai generated)\s*:", text, maxsplit=1, flags=re.I)[0]
    return text.strip()


def gold_chunks_for_claim(claim_spans: Sequence[dict], chunks: Sequence, min_containment: float = 0.6) -> set[str]:
    """chunk_ids that best contain the annotators' original evidence for this claim (empty set = not evaluable)."""
    chunk_tokens = None
    gold: set[str] = set()
    for s in claim_spans:
        orig = extract_original(s.get("meta"))
        q = set(tokenize(orig))
        if len(q) < 2:
            continue
        if chunk_tokens is None:
            chunk_tokens = [(c.chunk_id, set(tokenize(c.text))) for c in chunks]
        conts = [(cid, len(q & toks) / len(q)) for cid, toks in chunk_tokens]
        best = max((v for _, v in conts), default=0.0)
        if best >= min_containment:
            gold |= {cid for cid, v in conts if v >= best - 0.05}
    return gold


def reciprocal_rank(ranked_ids: Sequence[str], gold: set[str]) -> float:
    for i, cid in enumerate(ranked_ids, 1):
        if cid in gold:
            return 1.0 / i
    return 0.0


def evaluate_rankings(records: Iterable[dict], ks: Sequence[int] = (1, 3, 5, 10), n_boot: int = 500, seed: int = 42) -> dict:
    """records: dicts with keys retriever -> ranked chunk_ids, gold (set), n_chunks, task_type.

    Returns {retriever: {task_type|'ALL': {n, recall@k, hit@k, mrr, hit@k_ci}}} plus a random baseline.
    """
    rng = np.random.default_rng(seed)
    acc = defaultdict(lambda: defaultdict(list))
    for r in records:
        gold = r["gold"]
        for ret, ranked in list(r["rankings"].items()) + [("random_expected" if "random" in r["rankings"] else "random", None)]:
            row = {}
            N, g = max(r["n_chunks"], 1), min(len(gold), max(r["n_chunks"], 1))
            for k in ks:
                if ranked is None:      # exact expectation for a uniformly random ranking
                    row[f"hit@{k}"] = 1.0 if k >= N else 1.0 - comb(N - g, k) / comb(N, k)
                    row[f"recall@{k}"] = min(k, N) / N
                else:
                    top = set(ranked[:k])
                    row[f"hit@{k}"] = float(bool(top & gold))
                    row[f"recall@{k}"] = len(top & gold) / len(gold)
            if ranked is not None:
                row["mrr"] = reciprocal_rank(ranked, gold)
            for grp in ("ALL", r["task_type"]):
                acc[ret][grp].append(row)
    out: dict = {}
    for ret, groups in acc.items():
        out[ret] = {}
        for grp, rows in groups.items():
            m = {"n_claims": len(rows)}
            for key in rows[0]:
                vals = np.array([x[key] for x in rows])
                m[key] = float(vals.mean())
            for k in ks:
                v = np.array([x[f"hit@{k}"] for x in rows])
                if len(v) > 1 and n_boot:
                    bs = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
                    m[f"hit@{k}_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            out[ret][grp] = m
    return out

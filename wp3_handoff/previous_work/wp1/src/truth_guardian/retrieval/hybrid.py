"""Hybrid retrieval = Reciprocal Rank Fusion (RRF) of several retrievers (default: BM25 + semantic)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..schema import Chunk, Claim


def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """0-based rank of every item (stable for ties)."""
    order = np.argsort(-scores, kind="stable")
    r = np.empty(len(scores), dtype=int)
    r[order] = np.arange(len(scores))
    return r


def rrf_fuse(score_arrays: Sequence[np.ndarray], weights: Sequence[float] | None = None, k: int = 60) -> np.ndarray:
    weights = weights or [1.0] * len(score_arrays)
    fused = np.zeros(len(score_arrays[0]))
    for s, w in zip(score_arrays, weights):
        fused += w / (k + ranks_from_scores(s) + 1)
    return fused


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: Sequence, weights: Sequence[float] | None = None, rrf_k: int = 60):
        self.retrievers, self.weights, self.rrf_k = list(retrievers), weights, rrf_k

    def prepare(self, chunks: Sequence[Chunk], claims: Sequence[Claim] = ()) -> None:
        for r in self.retrievers:                       # components shared with other retrievers are only prepared once
            r.prepare(chunks, claims)

    def score(self, claim: Claim, chunks: Sequence[Chunk]) -> np.ndarray:
        return rrf_fuse([r.score(claim, chunks) for r in self.retrievers], self.weights, self.rrf_k)

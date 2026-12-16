"""BM25 (Okapi, Lucene-style non-negative IDF) - self-contained, no `rank-bm25` dependency needed.

idf_mode="global": document frequencies come from every chunk passed to `prepare` (stable IDF; no labels used => no leakage).
idf_mode="local" : df computed only on the chunks of the sample being scored (what rank_bm25 would do per sample).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np

from ..schema import Chunk, Claim
from ..text_utils import tokenize


class BM25Retriever:
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75, idf_mode: str = "global"):
        self.k1, self.b, self.idf_mode = k1, b, idf_mode
        self._tf: dict[str, tuple[Counter, int]] = {}
        self.df: Counter = Counter()
        self.N = 0
        self.avgdl = 1.0

    def _tok(self, chunk: Chunk):
        hit = self._tf.get(chunk.text)
        if hit is None:
            toks = tokenize(chunk.text)
            hit = (Counter(toks), len(toks))
            self._tf[chunk.text] = hit
        return hit

    def prepare(self, chunks: Sequence[Chunk], claims: Sequence[Claim] = ()) -> None:
        self._tf.clear()
        df, total = Counter(), 0
        for ch in chunks:
            tf, n = self._tok(ch)
            df.update(tf.keys())
            total += n
        self.df, self.N, self.avgdl = df, len(chunks), max(total / max(len(chunks), 1), 1.0)
        self.prepared = True

    def _idf(self, term: str, local_df: Counter | None, n_local: int) -> float:
        df, N = (local_df[term], n_local) if local_df is not None else (self.df.get(term, 0), self.N)
        return math.log((N - df + 0.5) / (df + 0.5) + 1.0)

    def score(self, claim: Claim, chunks: Sequence[Chunk]) -> np.ndarray:
        q = set(tokenize(claim.text))
        toks = [self._tok(c) for c in chunks]
        local_df = None
        if self.idf_mode == "local" or self.N == 0:
            local_df = Counter()
            for tf, _ in toks:
                local_df.update(tf.keys())
        n_local = len(chunks)
        avgdl = self.avgdl if local_df is None else max(sum(n for _, n in toks) / max(n_local, 1), 1.0)
        out = np.zeros(len(chunks))
        for t in q:
            idf = self._idf(t, local_df, n_local)
            for i, (tf, dl) in enumerate(toks):
                f = tf.get(t, 0)
                if f:
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
        return out

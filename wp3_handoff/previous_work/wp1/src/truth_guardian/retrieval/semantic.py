"""Dense / semantic retrieval.

backend="sentence-transformers": real semantic embeddings (default model all-MiniLM-L6-v2) - needs `pip install sentence-transformers`.
backend="tfidf"                : sparse TF-IDF cosine (offline fallback; it is lexical, NOT truly semantic).
backend="auto"                 : sentence-transformers if importable, else tfidf (with a warning).

Embeddings are computed once for all unique texts (`prepare`) and cached on disk when `cache_dir` is given.
`GlobalVectorIndex` (FAISS if installed, numpy otherwise) is provided for corpus-level search (e.g. FEVER-style open-domain retrieval).
"""
from __future__ import annotations

import hashlib
import json
import threading
import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from ..schema import Chunk, Claim
from ..text_utils import tokenize

log = logging.getLogger("truth_guardian")


def _st_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


class SemanticRetriever:
    name = "semantic"

    def __init__(self, backend: str = "auto", model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 cache_dir: str | Path | None = None, batch_size: int = 64, revision: str = "", device: str | None = None):
        if backend == "auto":
            backend = "sentence-transformers" if _st_available() else "tfidf"
            if backend == "tfidf":
                log.warning("sentence-transformers not installed -> using TF-IDF fallback (lexical!). pip install sentence-transformers")
        if backend not in ("sentence-transformers", "tfidf"): raise ValueError("invalid backend")
        self.revision, self.device = revision, device
        self._lock = threading.RLock()
        self.backend, self.model_name, self.batch_size = backend, model, batch_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._model = None
        self._vec = None
        self._row: dict[str, int] = {}
        self._mat = None

    # ---------------------------------------------------------------- encoding
    def _encode(self, texts: list[str]):
        if self.backend == "sentence-transformers":
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name, revision=self.revision or None, device=self.device, local_files_only=True)
            from ..tokenization import count_tokens, split_budget
            windows=[]; owners=[]
            for i,text in enumerate(texts):
                parts=[text] if count_tokens(text)<=256 else [text[a:b] for a,b in split_budget(text,256,0)]
                windows.extend(parts); owners.extend([i]*len(parts))
            if not texts: return np.empty((0,384),dtype='float32')
            enc=self._model.encode(windows,batch_size=self.batch_size,normalize_embeddings=True,show_progress_bar=len(windows)>500,convert_to_numpy=True)
            out=np.zeros((len(texts),384),dtype='float32')
            np.add.at(out,owners,enc)
            out/=np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)
            return out
        return self._vec.transform(texts)   # tfidf -> L2-normalised sparse rows

    def _cache_file(self, texts: list[str]) -> Path | None:
        if not self.cache_dir or self.backend != "sentence-transformers":
            return None
        h = hashlib.sha256(json.dumps({"texts":texts,"model":self.model_name,"revision":self.revision,"normalize":True,"dtype":"float32","max_tokens":256,"long_text":"mean_windows_v1","backend":self.backend},sort_keys=True).encode()).hexdigest()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir / f"emb_{h}.npy"

    def prepare(self, chunks: Sequence[Chunk], claims: Sequence[Claim] = ()) -> None:
        texts = list(dict.fromkeys([c.text for c in chunks] + [c.text for c in claims]))
        if self.backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 2),
                                        sublinear_tf=True, min_df=1)
            self._vec.fit([c.text for c in chunks] or ["empty_placeholder"])
        cf = self._cache_file(texts)
        if cf is not None and cf.exists():
            meta=cf.with_suffix(".json")
            if not meta.exists() or json.loads(meta.read_text()).get("sha256") != hashlib.sha256(cf.read_bytes()).hexdigest():
                raise ValueError("embedding cache checksum mismatch")
            self._mat = np.load(cf, allow_pickle=False)
            if self._mat.shape != (len(texts),384) or not np.isfinite(self._mat).all():
                raise ValueError("invalid embedding cache")
            log.info("loaded cached embeddings %s", cf.name)
        else:
            log.info("encoding %d unique texts with %s ...", len(texts), self.backend)
            self._mat = self._encode(texts)
            if cf is not None:
                import os, tempfile
                with tempfile.NamedTemporaryFile(dir=cf.parent,suffix=".npy",delete=False) as f:
                    tmp=f.name; np.save(f,self._mat)
                os.replace(tmp,cf)
                cf.with_suffix(".json").write_text(json.dumps({"model":self.model_name,"revision":self.revision,"texts":len(texts),"shape":list(self._mat.shape),"sha256":hashlib.sha256(cf.read_bytes()).hexdigest(),"normalize":True,"dtype":"float32"},indent=2))
        self._row = {t: i for i, t in enumerate(texts)}
        self.prepared = True

    def _rows(self, texts: list[str]):
        missing = list(dict.fromkeys(t for t in texts if t not in self._row))
        if missing:                                    # online use: texts not seen in prepare()
            new = self._encode(missing)
            if self.backend == "tfidf":
                from scipy.sparse import vstack
                self._mat = vstack([self._mat, new]).tocsr()
            else:
                self._mat = np.vstack([self._mat, new])
            for t in missing:
                self._row[t] = len(self._row)
        return [self._row[t] for t in texts]

    def score(self, claim: Claim, chunks: Sequence[Claim | Chunk]) -> np.ndarray:
        rows = self._rows([claim.text] + [c.text for c in chunks])
        q, C = self._mat[rows[0]], self._mat[rows[1:]]
        s = C @ q.T
        return np.asarray(s.todense()).ravel() if hasattr(s, "todense") else np.asarray(s).ravel()


class GlobalVectorIndex:
    """Corpus-level nearest-neighbour index (FAISS inner-product if available, else numpy)."""

    def __init__(self, embeddings: np.ndarray):
        self.emb = np.ascontiguousarray(embeddings.astype("float32"))
        self.faiss = None
        try:
            import faiss
            self.faiss = faiss.IndexFlatIP(self.emb.shape[1])
            self.faiss.add(self.emb)
        except Exception:
            pass

    def search(self, queries: np.ndarray, k: int = 5):
        q = np.ascontiguousarray(queries.astype("float32"))
        if self.faiss is not None:
            scores, idx = self.faiss.search(q, k)
            return scores, idx
        sims = q @ self.emb.T
        idx = np.argsort(-sims, axis=1)[:, :k]
        return np.take_along_axis(sims, idx, axis=1), idx

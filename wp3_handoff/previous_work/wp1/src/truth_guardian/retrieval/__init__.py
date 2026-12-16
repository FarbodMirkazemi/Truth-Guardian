from .bm25 import BM25Retriever
from .hybrid import HybridRetriever, ranks_from_scores, rrf_fuse
from .semantic import GlobalVectorIndex, SemanticRetriever


def build_retrievers(cfg, cache_dir=None) -> dict:
    """Return {'bm25': ..., 'semantic': ..., 'hybrid': ...} sharing the same component instances."""
    bm25 = BM25Retriever(cfg.bm25_k1, cfg.bm25_b, cfg.bm25_idf)
    sem = SemanticRetriever(cfg.semantic_backend, cfg.semantic_model, cache_dir)
    return {"bm25": bm25, "semantic": sem, "hybrid": HybridRetriever([bm25, sem], rrf_k=cfg.rrf_k)}

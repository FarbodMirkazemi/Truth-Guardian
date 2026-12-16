"""Central configuration: folder layout + every tunable hyper-parameter in one place."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Paths:
    root: Path = PROJECT_ROOT
    raw: Path = PROJECT_ROOT / "data" / "raw"              # original files (parquet/csv/json...)
    interim: Path = PROJECT_ROOT / "data" / "interim"      # chunks, claims, evidence rankings
    processed: Path = PROJECT_ROOT / "data" / "processed"  # cleaned datasets (train/val/test)
    exports: Path = PROJECT_ROOT / "data" / "exports"      # final hand-off files for Person 2
    reports: Path = PROJECT_ROOT / "reports"
    figures: Path = PROJECT_ROOT / "reports" / "figures"

    @classmethod
    def with_root(cls, root: str | Path) -> "Paths":
        """Re-root every folder (useful to run on another disk / scratch dir)."""
        r = Path(root)
        return cls(root=r, raw=r / "data" / "raw", interim=r / "data" / "interim", processed=r / "data" / "processed",
                   exports=r / "data" / "exports", reports=r / "reports", figures=r / "reports" / "figures")

    def make(self) -> "Paths":
        for p in (self.raw, self.interim, self.processed, self.exports, self.reports, self.figures):
            p.mkdir(parents=True, exist_ok=True)
        return self


@dataclass
class Settings:
    seed: int = 42
    # ---- D02 cleaning / splitting
    val_fraction: float = 0.10          # carved out of train, grouped by context (no leakage)
    drop_exact_duplicates: bool = True  # duplicates on (context, output)
    drop_low_quality: bool = False      # True => drop quality in {incorrect_refusal, truncated}
    # ---- D03 chunking
    chunk_max_words: int = 100
    chunk_overlap_sentences: int = 1
    # ---- D04 claim extraction
    min_claim_words: int = 1  # never reject a factual statement by word count alone
    split_semicolons: bool = True
    use_spacy: bool = False             # True => spaCy sentence splitter if installed
    # ---- D05 retrieval
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_idf: str = "local"             # "local" (df of one sample's chunks; best in ablation) | "global" (corpus df)
    semantic_backend: str = "auto"      # "auto" | "sentence-transformers" | "tfidf"
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rrf_k: int = 60
    store_topk: int = 10                # ranked chunks stored per claim per retriever
    export_topk: int = 5                # evidence items per claim in the final hand-off
    # ---- D06 evaluation
    eval_ks: tuple = (1, 3, 5, 10)
    gold_min_containment: float = 0.6   # see retrieval/evaluation.py
    bootstrap_iters: int = 500
    chunk_max_tokens: int = 192  # includes encoder special tokens
    chunk_overlap_tokens: int = 24
    model_revision: str = ""
    hybrid_weights: tuple = (1.0, 1.0)

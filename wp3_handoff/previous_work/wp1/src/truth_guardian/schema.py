"""Shared data contract between the 4 team members.

The PDF asks for one common output with the fields:
    claim_id, verdict, evidence, confidence, risk_score
Person 1 fills claim_id/claim_text/evidence; Persons 2 and 3 fill verdict/confidence/risk_score.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

TASK_TYPES = ("QA", "Summary", "Data2txt")

# Claim-level vocabulary; pair-level NLI labels are a separate layer.
SUPPORTED = "supported"        # entailed by the evidence            -> "Grounded"
UNSUPPORTED = "unsupported"    # insufficient document evidence; never infer from one neutral pair
CONTRADICTED = "contradicted"  # conflicts with the evidence         -> "Hallucinated (contradiction)"
VERDICTS = (SUPPORTED, UNSUPPORTED, CONTRADICTED)


@dataclass
class Chunk:
    chunk_id: str
    sample_id: str
    doc_id: int
    text: str
    start: Optional[int]      # char offsets in the cleaned context (None for synthetic Data2txt chunks)
    end: Optional[int]
    section: str = "text"     # passage | text | profile | hours | attribute:<name> | review:<i>
    n_words: int = 0
    token_count: int = 0
    source_id: str = ""
    field_path: str = ""
    provenance: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Claim:
    claim_id: str
    sample_id: str
    idx: int
    text: str
    start: int                # char offsets in the cleaned AI answer
    end: int
    is_checkable: bool = True
    non_checkable_reason: str = ""
    source_spans: list = field(default_factory=list)
    normalized_text: str = ""
    contextualized_text: str = ""
    uncertainty: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvidenceItem:
    chunk_id: str
    doc_id: int
    text: str
    score: float
    rank: int
    retriever: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ClaimResult:
    """One row of the shared output contract."""
    claim_id: str
    claim_text: str
    evidence: list = field(default_factory=list)    # list[EvidenceItem-dict]
    verdict: Optional[str] = None                   # filled by Person 2
    confidence: Optional[float] = None              # filled by Person 2
    risk_score: Optional[float] = None              # filled by Person 3
    start: Optional[int] = None
    end: Optional[int] = None
    is_checkable: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

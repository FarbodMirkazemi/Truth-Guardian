import math
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator

THRESHOLD = 0.502388896556772

class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

class Document(StrictModel):
    doc_id: StrictStr = Field(min_length=1, max_length=128)
    text: StrictStr = Field(max_length=100000)

class AnalysisRequest(StrictModel):
    question: StrictStr = Field(max_length=10000)
    response: StrictStr = Field(min_length=1, max_length=100000)
    reference_context: StrictStr | list[Document] | None = None

    @model_validator(mode='after')
    def validate_request(self):
        if not self.question.strip():
            raise ValueError('question must contain text')
        if not self.response.strip():
            raise ValueError('response must contain text')
        try:
            for text in [self.question, self.response, self.context()]:
                text.encode('utf-8', errors='strict')
        except UnicodeError:
            raise ValueError('Text contains invalid Unicode') from None
        if isinstance(self.reference_context, list):
            if len(self.reference_context) > 20:
                raise ValueError('At most 20 documents')
            ids = [d.doc_id for d in self.reference_context]
            if len(ids) != len(set(ids)):
                raise ValueError('Document IDs must be unique')
        return self

    def context(self):
        if isinstance(self.reference_context, list):
            return '\n\n'.join(d.text for d in self.reference_context)
        return self.reference_context or ''

    def documents(self):
        if isinstance(self.reference_context, list):
            return [d.model_dump() for d in self.reference_context]
        return [{'doc_id': '0', 'text': self.reference_context or ''}]

class Span(StrictModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    start_utf16: int = Field(ge=0)
    end_utf16: int = Field(gt=0)
    text: str
    score: float = Field(ge=0, le=1, description='Uncalibrated Lettuce localization score; a suspect span is not an independently verified factual error.')

class Components(StrictModel):
    lettuce_large: float = Field(ge=0, le=1)
    clean_hybrid: float = Field(ge=0, le=1)

class Warning(StrictModel):
    code: str
    message: str

class ClaimSpan(StrictModel):
    start: int
    end: int
    text: str
    utf16_start: int | None = None
    utf16_end: int | None = None

class EvidenceOffset(StrictModel):
    evidence_id: str
    source_id: str
    start: int | None
    end: int | None
    field_path: str

    @model_validator(mode='after')
    def paired_offsets(self):
        if (self.start is None) != (self.end is None):
            raise ValueError('Evidence offsets must both be known or both be null')
        return self

class Retrieval(StrictModel):
    rank: int | None
    score: float | None
    method: str

class NLIScores(StrictModel):
    entailment_score: float = Field(ge=0, le=1)
    contradiction_score: float = Field(ge=0, le=1)
    neutral_score: float = Field(ge=0, le=1)

class ClaimEvidence(StrictModel):
    candidate_id: str
    document_evidence_ids: list[str]
    text: str
    source_offsets: list[EvidenceOffset]
    retrieval: Retrieval
    roles: list[str]
    operational_contradiction_weight: float
    nli_scores: NLIScores
    model_scores: dict[str, NLIScores]

class Claim(StrictModel):
    claim_id: str
    claim_text: str
    contextualized_text: str
    source_spans: list[ClaimSpan]
    is_checkable: bool
    extraction_uncertainty: list[str]
    operational_state: Literal['non_checkable', 'uncertain', 'conflicting_evidence', 'provisional', 'insufficient_evidence', 'unprocessed', 'processing_error']
    verdict: str | None
    confidence: float | None = Field(description='Uncalibrated evidence-level NLI score; not claim correctness probability.')
    confidence_semantics: str
    risk_score: float | None
    risk_score_semantics: str
    evidence: list[ClaimEvidence]
    explanation: str
    candidate_count: int = Field(ge=0)
    valid_candidate_count: int = Field(ge=0)
    conflicting_evidence: bool

class DocumentProvenance(StrictModel):
    doc_id: str
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')

class AnalysisResult(StrictModel):
    analysis_id: str
    schema_version: Literal['truth-guardian-api/1.0'] = 'truth-guardian-api/1.0'
    status: Literal['completed', 'partial', 'abstained']
    label: Literal['hallucination_detected', 'hallucination_not_detected', 'insufficient_evidence']
    decision: int | None
    score: float | None = Field(default=None, ge=0, le=1)
    threshold: float = THRESHOLD
    score_semantics: str = 'Uncalibrated equal-weight fusion score; not a validated probability.'
    calibrated_probability: None = None
    model_version: Literal['wp3.6_equal_weight_fusion'] = 'wp3.6_equal_weight_fusion'
    original_response: str
    component_scores: Components | None = None
    spans: list[Span] = []
    offset_convention: str = 'Python Unicode code points, end exclusive; UTF-16 offsets also supplied. Text is not normalized.'
    claims: list[Claim] = []
    evidence: list[DocumentProvenance] = []
    warnings: list[Warning] = []
    abstention_reasons: list[str] = []
    duration_seconds: float = Field(ge=0)
    queue_wait_seconds: float = Field(default=0, ge=0)
    device: Literal['cpu', 'cuda']
    policy_sha256: str
    limitations: list[str] = ['Historical evaluation is exposure affected; independent human-verified generalization is unestablished.', 'Spans are Lettuce localization; claim evidence assessments are distinct from response fusion.']

    @model_validator(mode='after')
    def coherent(self):
        if self.threshold != THRESHOLD:
            raise ValueError('Frozen threshold mismatch')
        if self.status == 'abstained':
            if self.decision is not None or self.score is not None:
                raise ValueError('Abstention must not carry a decision/score')
            if self.label != 'insufficient_evidence':
                raise ValueError('Abstention label mismatch')
        else:
            if self.score is None or self.decision != int(self.score >= self.threshold):
                raise ValueError('Score/decision mismatch')
            if self.component_scores is None or not math.isclose(self.score, .5 * (self.component_scores.lettuce_large + self.component_scores.clean_hybrid), abs_tol=1e-12):
                raise ValueError('Frozen fusion mismatch')
            expected = 'hallucination_detected' if self.decision else 'hallucination_not_detected'
            if self.label != expected:
                raise ValueError('Decision label mismatch')
        for s in self.spans:
            if s.end > len(self.original_response) or self.original_response[s.start:s.end] != s.text:
                raise ValueError('Span/source mismatch')
            if s.start_utf16 != utf16_offset(self.original_response, s.start) or s.end_utf16 != utf16_offset(self.original_response, s.end):
                raise ValueError('UTF-16 offset mismatch')
        for claim in self.claims:
            for s in claim.source_spans:
                if not 0 <= s.start < s.end <= len(self.original_response) or self.original_response[s.start:s.end] != s.text:
                    raise ValueError('Claim source span mismatch')
                if s.utf16_start is not None and s.utf16_start != utf16_offset(self.original_response, s.start):
                    raise ValueError('Claim UTF-16 mismatch')
                if s.utf16_end is not None and s.utf16_end != utf16_offset(self.original_response, s.end):
                    raise ValueError('Claim UTF-16 mismatch')
        return self

class ErrorDetail(StrictModel):
    code: str
    message: str
    retryable: bool

class ErrorResponse(StrictModel):
    analysis_id: str
    status: Literal['failed'] = 'failed'
    error: ErrorDetail

class Health(StrictModel):
    status: Literal['ok'] = 'ok'
    service: Literal['truth-guardian'] = 'truth-guardian'
    api_version: Literal['1.0.0'] = '1.0.0'

class Readiness(StrictModel):
    state: Literal['starting', 'ready', 'failed', 'stopping', 'stopped']
    ready: bool
    busy: bool
    queued: int = Field(ge=0)
    queue_capacity: int = Field(ge=1)
    device_requested: Literal['cpu', 'cuda', 'auto']
    device_actual: Literal['cpu', 'cuda', 'auto'] | None
    error_code: str | None
    initialization_seconds: float | None
    completed: int = Field(ge=0)
    failed: int = Field(ge=0)
    loaded_components: dict[str, int]

class ModelMetadata(StrictModel):
    model_version: Literal['wp3.6_equal_weight_fusion']
    components: Components
    threshold: float
    comparison: Literal['>=']
    additional_fusion_calibration: Literal[False]
    score_semantics: str
    model_fallback: str
    hardware_fallback: str
    offsets: str
    independent_human_validation: Literal[False]

def utf16_offset(text, index):
    if not 0 <= index <= len(text):
        raise ValueError('Offset out of range')
    return len(text[:index].encode('utf-16-le')) // 2

def localized_spans(answer, spans):
    out = []
    for s in spans:
        a, b = s['start'], s['end']
        if not 0 <= a < b <= len(answer) or answer[a:b] != s['text']:
            raise ValueError('Invalid model localization')
        out.append(Span(start=a, end=b, start_utf16=utf16_offset(answer, a), end_utf16=utf16_offset(answer, b), text=s['text'], score=float(s['score'])))
    return out

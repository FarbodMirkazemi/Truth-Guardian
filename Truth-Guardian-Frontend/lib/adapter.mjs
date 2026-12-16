export function validSpan(text, start, end, expected) {
  const boundary = n => !(n > 0 && n < text.length && /[\uD800-\uDBFF]/.test(text[n - 1]) && /[\uDC00-\uDFFF]/.test(text[n]));
  return Number.isInteger(start) && Number.isInteger(end) && start >= 0 && end > start && end <= text.length && boundary(start) && boundary(end) && (expected === undefined || text.slice(start, end) === expected);
}
export function adaptAnalysis(snapshot, backend) {
  if (backend.schema_version !== 'truth-guardian-api/1.0' || backend.original_response !== snapshot.values.answer ||
      !['hallucination_detected', 'hallucination_not_detected', 'insufficient_evidence'].includes(backend.label)) throw new Error('The analysis does not match the submitted response or supported API contract.');
  const warnings = [...(backend.warnings || []).map(w => w.message)];
  const text = backend.original_response;
  const annotations = [];
  for (const [i, span] of (backend.spans || []).entries()) {
    if (!validSpan(text, span.start_utf16, span.end_utf16, span.text)) { warnings.push('An invalid localization span was omitted.'); continue; }
    annotations.push({ kind: 'localization', claim_id: 'localization-' + i, claim_text: span.text, source_spans: [{ start: span.start_utf16, end: span.end_utf16 }], explanation: 'Lettuce component suspicion; not a fused claim verdict or a verified factual error.', evidence: [], localization_score: span.score });
  }
  for (const claim of backend.claims || []) {
    const source_spans = (claim.source_spans || []).flatMap(s => {
      if (!validSpan(text, s.utf16_start, s.utf16_end, s.text)) { warnings.push('A claim span without valid UTF-16 offsets was omitted.'); return []; }
      return [{ start: s.utf16_start, end: s.utf16_end }];
    });
    annotations.push({ ...claim, kind: 'claim', source_spans, evidence: (claim.evidence || []).map(e => ({ ...e, evidence_ids: e.document_evidence_ids || [], source_ids: [...new Set((e.source_offsets || []).map(o => o.source_id))] })) });
  }
  return {
    id: backend.analysis_id, type: 'Live frozen-model analysis', live: true, title: 'Response analysis', question: snapshot.values.question,
    backend, warnings, sources: snapshot.references.map(r => ({ ...r, id: String(r.id), note: 'User-supplied reference; not independently retrieved or verified.' })),
    result: { original_answer: text, risk_score: backend.score, verdict: backend.label, claims: annotations },
  };
}
// UTF-16 only for live annotations. Demo records retain their original code-point convention.
export function liveSegments(answer, annotations) {
  const usable = annotations.flatMap(claim => (claim.source_spans || []).filter(s => validSpan(answer, s.start, s.end)).map(s => ({ ...s, claim })));
  const bounds = [...new Set([0, answer.length, ...usable.flatMap(s => [s.start, s.end])])].sort((a,b) => a-b);
  return bounds.slice(0,-1).map((start,i) => ({ start, text: answer.slice(start,bounds[i+1]), claims: [...new Set(usable.filter(s => s.start <= start && s.end >= bounds[i+1]).map(s => s.claim))] }));
}

"""Transparent provisional WP2 decision baseline. Final aggregation/risk belongs to WP3."""
from collections import Counter
import numpy as np

def decide_claim(claim,outputs,n_chunks,threshold=.8,neutral_threshold=.6):
    if not 0<threshold<1:raise ValueError('invalid threshold')
    base={'claim_id':claim['claim_id'],'claim_text':claim['claim_text'],'source_spans':claim['source_spans'],'is_checkable':claim['is_checkable'],'extraction_uncertainty':claim['uncertainty'],'evidence_ids':sorted({i for p in outputs for i in p['evidence_ids']}),'evidence_count':len({p['premise'] for p in outputs if p['candidate_kind']=='pair'}),'verdict':None,'confidence':None,'confidence_semantics':'uncalibrated evidence-level NLI score; not probability of claim correctness','risk_score':None,'conflicting_evidence':False,'missing_evidence':not bool(outputs),'decision_scope':'retrieved candidates; provisional, not exhaustive document verification'}
    if not claim['is_checkable']:return {**base,'operational_state':'non_checkable','non_support_score':None}
    valid=[p for p in outputs if p['inference_status']=='ok']
    if not outputs:return {**base,'operational_state':'insufficient_evidence','non_support_score':None}
    if not valid:return {**base,'operational_state':'processing_error','non_support_score':None}
    ent=max(p['entailment_score'] for p in valid);con=max(p['contradiction_score'] for p in valid)
    base.update(max_entailment=ent,max_contradiction=con,non_support_score=max(1-ent,con),decision_score_semantics='max(1 - strongest entailment, strongest contradiction); provisional detection diagnostic, not calibrated risk',missing_evidence=False)
    if ent>=threshold and con>=threshold:return {**base,'operational_state':'conflicting_evidence','conflicting_evidence':True}
    hard={'unresolved_reference','negation_scope_requires_review'}&set(claim['uncertainty'])
    if hard:return {**base,'operational_state':'uncertain'}
    if con>=threshold:return {**base,'verdict':'contradicted','confidence':con,'operational_state':'provisional'}
    if ent>=threshold:return {**base,'verdict':'supported','confidence':ent,'operational_state':'provisional'}
    unique_pairs={p['premise']:p for p in valid if p['candidate_kind']=='pair'}
    full_coverage=len({i for p in unique_pairs.values() for i in p['evidence_ids']})>=n_chunks>0
    # All examined sources neutral is still a model-based provisional verdict, never an established fact.
    if full_coverage and unique_pairs and all(p['neutral_score']>=neutral_threshold for p in unique_pairs.values()):
        return {**base,'verdict':'unsupported','confidence':min(p['neutral_score'] for p in unique_pairs.values()),'operational_state':'insufficient_evidence','decision_scope':'all available chunks examined; provisional NLI insufficiency'}
    return {**base,'operational_state':'insufficient_evidence'}

def aggregate_response(claims,aggregation='max'):
    values=[c['non_support_score'] for c in claims if c['is_checkable'] and c.get('non_support_score') is not None]
    if aggregation not in ('max','mean','top3_mean'):raise ValueError('unknown response aggregation')
    score=None if not values else max(values) if aggregation=='max' else float(np.mean(values if aggregation=='mean' else sorted(values,reverse=True)[:3]))
    return {'provisional_detection_score':score,'score_semantics':'aggregation of max(lack of entailment, contradiction) diagnostics; uncalibrated, NOT final Hallucination Risk Score','aggregation':aggregation,'verdict_counts':dict(Counter(c['verdict'] or c['operational_state'] for c in claims)),'risk_score':None,'scored_claims':len(values),'checkable_claims':sum(c['is_checkable'] for c in claims)}

"""Frozen probability fusion and explicit completeness; no labels enter scoring."""
from __future__ import annotations
import sys,math,collections,hashlib,json
from .integrity import upstream
from .validation import ValidationFailure,SC,probability,unique,span,decision,STATUSES,number
sys.path.insert(0,str(upstream()/'previous_work/wp2/src'))
def decide_claim(*args,**kwargs):
 from truth_guardian_model.decisions import decide_claim as upstream_decide
 return upstream_decide(*args,**kwargs)

def pool(values,rule):
 values=[number(v,'claim_score') for v in values if v is not None]
 if not values:return None
 if rule=='max':return max(values)
 if rule=='mean':return sum(values)/len(values)
 if rule=='top3':return sum(sorted(values,reverse=True)[:3])/min(3,len(values))
 raise ValidationFailure('unsupported_configuration','Unknown pooling')

def fuse(candidates,predictions,cfg,registry=None):
 cs=unique(candidates,'candidate_id');by={};causes=collections.Counter();fused=[]
 for m in cfg['models']:
  by[m]=unique(predictions.get(m,[]),'candidate_id')
  if set(by[m])-cs.keys():raise ValidationFailure('candidate_identity','Prediction has unknown candidate')
 for cid,c in cs.items():
  rows=[];missing=False
  for m in cfg['models']:
   p=by[m].get(cid)
   if p is None:causes['missing_prediction']+=1;missing=True;continue
   for k in ['candidate_id','claim_id','response_id','evidence_ids','premise','hypothesis']:
    if k not in p or k not in c or p[k]!=c[k]:raise ValidationFailure('candidate_alignment',f'{cid}:{k}')
   status=p.get('inference_status')
   if status not in STATUSES:raise ValidationFailure('invalid_prediction_status',str(status))
   if registry:
    if p.get('model_id')!=registry[m]['model_id'] or p.get('model_revision')!=registry[m]['revision']:raise ValidationFailure('model_identity',m)
   if status!='ok':causes[status]+=1;missing=True;continue
   probability(p);rows.append(p)
  if missing or len(rows)!=len(cfg['models']):continue
  f={**c,'inference_status':'ok',**{s:sum(w*p[s] for w,p in zip(cfg['weights'],rows)) for s in SC},'model_scores':{m:{s:p[s] for s in SC} for m,p in zip(cfg['models'],rows)}};probability(f);fused.append(f)
 return fused,dict(causes)

def calibrate(score,artifact):
 if score is None or artifact is None:return None
 z=artifact['intercept']+artifact['slope']*number(score,'raw_response_score')
 return 1/(1+math.exp(-max(-700,min(700,z))))

def assess(request_id,answer,claims,candidates,predictions,n_chunks,cfg,registry=None,calibrator=None):
 unique(claims,'claim_id');cs=unique(candidates,'candidate_id');claimids={c['claim_id'] for c in claims}
 if any(c['claim_id'] not in claimids or c['response_id']!=request_id for c in candidates):raise ValidationFailure('claim_candidate_identity','Candidate belongs to another claim/response')
 claimmap={c['claim_id']:c for c in claims}
 for candidate in candidates:
  identity={k:candidate[k] for k in ('response_id','claim_id','evidence_ids','premise','hypothesis','retrieval_method')}
  if hashlib.sha256(json.dumps(identity,sort_keys=True,ensure_ascii=False).encode()).hexdigest()!=candidate['candidate_id']:raise ValidationFailure('candidate_identity','Canonical candidate content fingerprint mismatch')
  target=claimmap[candidate['claim_id']]
  if candidate['hypothesis']!=(target.get('contextualized_text') or target['claim_text']):raise ValidationFailure('claim_candidate_identity','Candidate hypothesis differs from prepared claim')
  if [e['evidence_id'] for e in candidate.get('evidence_offsets',[])]!=candidate['evidence_ids']:raise ValidationFailure('evidence_order','Offset provenance must match ordered evidence IDs')
 for c in claims:
  for s in c['source_spans']:span(answer,s)
 fused,causes=fuse(candidates,predictions,cfg,registry);by=collections.defaultdict(list);counts=collections.Counter(c['claim_id'] for c in candidates)
 for p in fused:by[p['claim_id']].append(p)
 details=[];values=[]
 for c in claims:
  pairs=by[c['claim_id']];d=decide_claim(c,pairs,n_chunks)
  raw=d.get('non_support_score');hard=bool({'unresolved_reference','negation_scope_requires_review'} & set(c.get('uncertainty',[])))
  if raw is not None and cfg['quality']:
   con=max(p['contradiction_score']*(.75 if p['candidate_kind']=='group' else 1/max(1,p.get('retrieval_rank') or 1)) for p in pairs);raw=max(1-d['max_entailment'],con)
  if cfg['uncertain'] and hard:raw=None
  if raw is not None:values.append(raw)
  state=d['operational_state']
  if c['is_checkable'] and not pairs and counts[c['claim_id']]:state='unprocessed'
  selected={}
  for label in ['entailment','contradiction']:
   if pairs:
    p=max(pairs,key=lambda p:(p[label+'_score'],p['candidate_id']));selected.setdefault(p['candidate_id'],[]).append('max_'+label)
  if pairs and cfg['quality']:
   weighted=max(pairs,key=lambda p:(p['contradiction_score']*(.75 if p['candidate_kind']=='group' else 1/max(1,p.get('retrieval_rank') or 1)),p['candidate_id']))
   selected.setdefault(weighted['candidate_id'],[]).append('max_weighted_contradiction')
  evidence=[]
  for p in pairs:
   if p['candidate_id'] in selected:
    evidence.append({'candidate_id':p['candidate_id'],'document_evidence_ids':p['evidence_ids'],'text':p['premise'],'source_offsets':p.get('evidence_offsets',[]),'retrieval':{'rank':p.get('retrieval_rank'),'score':p.get('retrieval_score'),'method':p.get('retrieval_method')},'roles':selected[p['candidate_id']],'operational_contradiction_weight':(.75 if p['candidate_kind']=='group' else 1/max(1,p.get('retrieval_rank') or 1)) if cfg['quality'] else 1.,'nli_scores':{s:p[s] for s in SC},'model_scores':p['model_scores']})
  explanation={'non_checkable':'Extraction marks this statement non-checkable.','uncertain':'Reference resolution or extraction uncertainty prevents a claim verdict.','conflicting_evidence':'Retrieved candidates show both strong support and contradiction.','unprocessed':'No candidate was successfully processed by every selected model.','processing_error':'No valid model prediction was available.','insufficient_evidence':'Available retrieved evidence does not establish a confident supported/contradicted verdict.'}.get(state)
  if explanation is None:explanation={'supported':'Strongest retrieved evidence provisionally entails this claim.','contradicted':'Retrieved evidence provisionally contradicts this claim.','unsupported':'All available chunks meet the provisional neutral-evidence rule; this does not establish factual falsity.'}.get(d['verdict'],'Evidence assessment remains uncertain.')
  details.append({'claim_id':c['claim_id'],'claim_text':c['claim_text'],'contextualized_text':c.get('contextualized_text',c['claim_text']),'source_spans':[span(answer,s) for s in c['source_spans']],'is_checkable':bool(c['is_checkable']),'extraction_uncertainty':list(c.get('uncertainty',[])),'operational_state':state,'verdict':d['verdict'],'confidence':d['confidence'],'confidence_semantics':d['confidence_semantics'],'risk_score':raw,'risk_score_semantics':'raw operational score;not factual correctness probability','evidence':evidence,'explanation':explanation,'candidate_count':counts[c['claim_id']],'valid_candidate_count':len(pairs),'conflicting_evidence':d['conflicting_evidence']})
 check=[d for d in details if d['is_checkable']];scored=sum(d['risk_score'] is not None for d in check);missing=sum(d['candidate_count']==0 for d in check);conflict=sum(d['conflicting_evidence'] for d in check);uncertain=sum(bool(d['extraction_uncertainty']) for d in check);invalid=len(candidates)-len(fused)
 warnings=[]
 if invalid:warnings.append({'code':'incomplete_candidates','count':invalid,'message':'Some candidates lack valid selected-model predictions.'})
 if missing:warnings.append({'code':'missing_evidence','count':missing,'message':'Some checkable claims have no retrieved evidence.'})
 if conflict:warnings.append({'code':'conflicting_evidence','count':conflict,'message':'Strong support and contradiction coexist.'})
 if uncertain:warnings.append({'code':'extraction_uncertainty','count':uncertain,'message':'Extraction/reference uncertainty persists.'})
 if scored<len(check):warnings.append({'code':'unscored_claims','count':len(check)-scored,'message':'A low score does not verify unscored claims.'})
 raw=pool(values,cfg['pool']);pred=decision(raw,cfg['threshold'])
 if not check:status='no_assessable_claims'
 elif not scored:status='processing_failure' if invalid else 'insufficient_evidence'
 else:status='partial' if warnings else 'complete'
 return {'schema_version':'truth-guardian-wp3.1/2.0.0','request_id':request_id,'original_answer':answer,'analysis_status':status,'decision':pred,'verdict':None if pred is None else 'hallucination_flagged' if pred else 'not_flagged','decision_semantics':'Operational flag;not_flagged is not proof of factual correctness','raw_response_score':raw,'calibrated_hallucination_probability':calibrate(raw,calibrator),'calibration_identity':None if calibrator is None else calibrator['identity'],'method':cfg['name'],'threshold':cfg['threshold'],'score_semantics':'raw operational non-support/contradiction indicator','coverage':{'total_claims':len(details),'checkable_claims':len(check),'scored_claims':scored,'unscored_checkable_claims':len(check)-scored,'non_checkable_claims':len(details)-len(check),'total_candidates':len(candidates),'valid_candidates':len(fused),'invalid_or_missing_candidates':invalid,'claims_missing_evidence':missing,'conflicting_claims':conflict,'claim_coverage':scored/len(check) if check else None,'analysis_complete':status=='complete'},'warnings':warnings,'abstention_reasons':[] if pred is not None else [status],'candidate_failure_causes':causes,'claims':details,'model_identity':registry or {},'timing':{},'errors':[]}

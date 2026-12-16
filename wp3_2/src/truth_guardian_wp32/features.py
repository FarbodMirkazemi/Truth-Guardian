"""One versioned inference-only feature function,shared by offline and live paths."""
from __future__ import annotations
import re,math,collections
import numpy as np
VERSION='wp3.2-features-1'
MODELS=('enhanced_base','enhanced_large');LABELS=('entailment_score','contradiction_score','neutral_score')
def _stats(out,prefix,values):
 a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
 for name,fun in [('min',np.min),('max',np.max),('mean',np.mean),('std',np.std),('median',np.median)]:out[prefix+'_'+name]=float(fun(a)) if len(a) else 0.
 for q in [.1,.25,.75,.9,.95]:out[prefix+'_q'+str(int(q*100))]=float(np.quantile(a,q)) if len(a) else 0.
 out[prefix+'_top3']=float(np.mean(sorted(a,reverse=True)[:3])) if len(a) else 0.
def _num(text):return {v.replace(',','') for v in re.findall(r'\b\d+(?:[.,]\d+)*\b',text)}
def _words(text):return set(re.findall(r'\w+',text.lower()))

def clock_values(text):
 """Explicit 12/24-hour clock syntax only; an inference feature, not a factual verdict."""
 out=set();occupied=[]
 for m in re.finditer(r'(?<![\w:])(\d{1,2})(?::(\d{1,2}))?\s*([ap])\.?m\.?(?!\w)',text,re.I):
  h=int(m[1]);minute=int(m[2] or 0)
  if 1<=h<=12 and 0<=minute<60:out.add((h%12+(12 if m[3].lower()=='p' else 0))*60+minute);occupied.append(m.span())
 for m in re.finditer(r'(?<![\w:])(\d{1,2}):(\d{1,2})(?![\d:])',text):
  if any(a<m.end() and m.start()<b for a,b in occupied):continue
  h,minute=map(int,m.groups())
  if 0<=h<24 and 0<=minute<60:out.add(h*60+minute)
 return out
def extract(prepared,predictions):
 """Never accepts labels,roles,split membership or generation-model metadata."""
 answer=prepared['answer'];question=prepared.get('question','');claims=prepared['claims'];chunks=prepared['chunks'];out={};check=[c for c in claims if c['is_checkable']];n=max(1,len(check));byclaim={c['claim_id']:c for c in claims}
 out.update(answer_chars=float(len(answer)),answer_words=float(len(re.findall(r'\w+',answer))),answer_sentences=float(len(re.findall(r'[.!?]+',answer))),question_words=float(len(re.findall(r'\w+',question))),answer_numeric_count=float(len(_num(answer))),answer_capital_tokens=float(len(re.findall(r'\b[A-Z][a-z]+\b',answer))),document_count=float(len(prepared.get('documents',[]))),context_chars=float(sum(len(d['text']) for d in prepared.get('documents',[]))),chunk_count=float(len(chunks)),missing_reference=float(not chunks),claim_count=float(len(claims)),checkable_claim_count=float(len(check)),noncheckable_ratio=float((len(claims)-len(check))/max(1,len(claims))),uncertain_claim_ratio=float(sum(bool(c.get('uncertainty')) for c in check)/n),unresolved_ratio=float(sum('unresolved_reference' in c.get('uncertainty',[]) for c in check)/n),composite_ratio=float(sum('possible_non_atomic' in c.get('uncertainty',[]) for c in check)/n),discontinuous_ratio=float(sum(len(c['source_spans'])>1 for c in check)/n))
 _stats(out,'claim_words',[len(c['claim_text'].split()) for c in check]);_stats(out,'chunk_tokens',[c.get('token_count',0) for c in chunks])
 indexes={};validsets={}
 for model in MODELS:
  rows=predictions.get(model,[]);index={}
  for p in rows:
   cid=p['candidate_id']
   if cid in index:raise ValueError('Duplicatecandidateidentity')
   if p['claim_id'] not in byclaim:raise ValueError('Unknownclaimidentity')
   if p.get('inference_status') not in {'ok','over_budget','missing_evidence','invalid_hypothesis','processing_error','resource_failure','invalid'}:raise ValueError('Unknownpredictionstatus')
   if p['inference_status']=='ok':
    probs=[p.get(k) for k in LABELS]
    if any(v is None or isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1 for v in probs) or abs(sum(probs)-1)>1e-5:raise ValueError('InvalidnamedNLIprobabilities')
   index[cid]=p
  indexes[model]=index;valid=[p for p in rows if p['inference_status']=='ok'];validsets[model]={p['candidate_id'] for p in valid};out[model+'_candidate_count']=float(len(rows));out[model+'_valid_count']=float(len(valid));out[model+'_overbudget_ratio']=sum(p['inference_status']=='over_budget' for p in rows)/max(1,len(rows));out[model+'_invalid_ratio']=(len(rows)-len(valid))/max(1,len(rows))
  for label in LABELS:_stats(out,model+'_'+label,[p[label] for p in valid])
  _stats(out,model+'_entropy',[-sum(float(p[k])*math.log(max(float(p[k]),1e-12)) for k in LABELS) for p in valid]);_stats(out,model+'_ent_con_margin',[p['entailment_score']-p['contradiction_score'] for p in valid])
  cc=collections.defaultdict(list)
  for p in valid:cc[p['claim_id']].append(p)
  risks=[];ents=[];cons=[];nr=[]
  for cid,ps in cc.items():
   e=max(p['entailment_score'] for p in ps);c=max(p['contradiction_score'] for p in ps);ents.append(e);cons.append(c);risks.append(max(1-e,c));nr.append(max(p['neutral_score'] for p in ps))
  _stats(out,model+'_claim_risk',risks);_stats(out,model+'_claim_ent',ents);_stats(out,model+'_claim_con',cons);out[model+'_claim_coverage']=len(cc)/n;out[model+'_highent_ratio']=sum(e>=.8 for e in ents)/n;out[model+'_highcon_ratio']=sum(c>=.8 for c in cons)/n;out[model+'_conflict_ratio']=sum(e>=.8 and c>=.8 for e,c in zip(ents,cons))/n;out[model+'_highrisk_ratio']=sum(r>=.7 for r in risks)/n
 shared=validsets[MODELS[0]] & validsets[MODELS[1]];fused=[];disagree=[]
 for cid in sorted(shared):
  p,q=(indexes[m][cid] for m in MODELS)
  if any(p[k]!=q[k] for k in ['response_id','claim_id','premise','hypothesis','evidence_ids']):raise ValueError('BaseLargeinputalignmentfailure')
  fused.append({**p,**{k:(p[k]+q[k])/2 for k in LABELS}});disagree.append(abs(p['entailment_score']-q['entailment_score'])+abs(p['contradiction_score']-q['contradiction_score']))
 _stats(out,'model_disagreement',disagree);out['paired_valid_count']=float(len(shared));out['paired_missing_ratio']=1-len(shared)/max(1,len(set(indexes[MODELS[0]])|set(indexes[MODELS[1]])))
 cc=collections.defaultdict(list)
 for p in fused:cc[p['claim_id']].append(p)
 quality=[];raw=[];lex=[];mismatch=[];ranks=[];retrieval=[];group_size=[];clock_missing=[]
 for cid,ps in cc.items():
  ent=max(p['entailment_score'] for p in ps);con=max(p['contradiction_score'] for p in ps);weighted=max(p['contradiction_score']*(.75 if p['candidate_kind']=='group' else 1/max(1,p.get('retrieval_rank') or 1)) for p in ps);quality.append(max(1-ent,weighted));raw.append(max(1-ent,con));best=max(ps,key=lambda p:p['entailment_score']);qn=_num(best['hypothesis']);pn=_num(best['premise']);mismatch.append(len(qn-pn)/max(1,len(qn)))
  qc=clock_values(best['hypothesis']);pc=clock_values(best['premise'])
  if qc:clock_missing.append(len(qc-pc)/len(qc))
  for p in ps:
   a,b=_words(p['hypothesis']),_words(p['premise']);lex.append(len(a&b)/max(1,len(a|b)));ranks.append(p.get('retrieval_rank') or 4);retrieval.append(p.get('retrieval_score') or 0.);group_size.append(len(p['evidence_ids']))
 _stats(out,'fused_quality_risk',quality);_stats(out,'fused_raw_risk',raw);_stats(out,'lexical_jaccard',lex);_stats(out,'numeric_missing_best_evidence',mismatch);_stats(out,'retrieval_rank',ranks);_stats(out,'retrieval_score',retrieval);_stats(out,'evidence_group_size',group_size);out['baseline_raw_score']=max(quality) if quality else 0.;out['baseline_assessable']=float(bool(quality));out['paired_claim_coverage']=len(cc)/n
 out['answer_clock_value_count']=float(len(clock_values(answer)));out['clock_claim_ratio']=sum(bool(clock_values(c['claim_text'])) for c in check)/n;out['clock_missing_best_evidence_mean']=float(np.mean(clock_missing)) if clock_missing else 0.
 if not all(math.isfinite(x) for x in out.values()):raise ValueError('Nonfinitefeature')
 return dict(sorted(out.items()))

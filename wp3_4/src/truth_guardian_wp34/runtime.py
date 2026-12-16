"""Importable v4 handoff. Default remains immutable WP3.1; candidate is explicit.

No dataset, annotation, prediction-table or split access exists in live inference.
"""
import pathlib,sys,json,hashlib,time,collections,os
ROOT=pathlib.Path(os.environ.get('TRUTH_GUARDIAN_WP34_ROOT',str(pathlib.Path(__file__).resolve().parents[2]))).resolve()
def read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf8'))
def imports():
 sys.path[:0]=[str(ROOT.parent/p) for p in ['wp3_1/src','wp3_2/src','wp3_handoff/src']]
 from truth_guardian_wp3.runtime import analyze,_documents,_options,schema_validate
 return analyze,_documents,_options,schema_validate

def analyze(question,answer,reference_documents,config=None):
 return imports()[0](question,answer,reference_documents,config)

def runtime_files(lock,root,name):
 root=pathlib.Path(root);policy=read(root/'configs/policies.v1.json')[name];cols=policy.get('feature_columns',[]);needed=[k for k in ['final_response','final_token','final_multitask','lettuce_base','lettuce_large'] if any(c.startswith(k+'_') for c in cols) or policy.get('score_column','').startswith(k+'_')];bases={read(root/'models/trained'/k/'config.json')['base'] for k in needed if k.startswith('final_')};prefixes=['src/truth_guardian_wp34/','models/policies/']+['models/trained/'+k+'/' for k in needed if k.startswith('final_')]+['models/'+k+'/' for k in needed if k.startswith('lettuce_')]+['models/'+k+'/' for k in bases];explicit={'configs/policies.v1.json','configs/selection.v1.json','configs/output.schema.v4.json'}
 return [rel for rel in lock['files'] if rel in explicit or any(rel.startswith(p) for p in prefixes)]

class Candidate:
 """One request worker. Retains CPU weights, uses at most one specialized GPU model.

 Call close() on worker shutdown. Do not share across concurrent threads.
 """
 def __init__(self,device='cpu',policy_name=None,include_legacy=True):
  import torch,joblib
  from .engine import Engine,digest
  self.Engine=Engine;self.device=device;self.include_legacy=include_legacy;self.engines={};self.active=None
  lock=read(ROOT/'manifests/final_policy_lock.json')
  self.name=policy_name or read(ROOT/'configs/selection.v1.json')['clean_candidate'];self.policy=read(ROOT/'configs/policies.v1.json')[self.name]
  for rel in runtime_files(lock,ROOT,self.name):
   if digest(ROOT/rel)!=lock['files'][rel]:raise ValueError('Frozen asset mismatch: '+rel)
  self.cal=joblib.load(ROOT/self.policy['calibrator_file']);self.classifier=joblib.load(ROOT/self.policy['classifier_file']) if self.policy.get('classifier_file') else None
  self.lock_sha256=digest(ROOT/'manifests/final_policy_lock.json');torch.set_num_threads(4)
 def _engine(self,kind):
  if self.active!=kind and self.active is not None:self.engines[self.active].model.to('cpu')
  if kind not in self.engines:self.engines[kind]=self.Engine(ROOT,'trained/'+kind if kind.startswith(('final_','pilot_')) else kind,self.device)
  else:self.engines[kind].model.to(self.device)
  self.active=kind;return self.engines[kind]
 def predict_specialized(self,question,context,answer):
  from .learning import specialized_features,calibrated
  from .verification import features,verify
  import numpy as np
  cols=self.policy.get('feature_columns',[]);needed=[k for k in ['final_response','final_token','final_multitask','lettuce_base','lettuce_large'] if any(c.startswith(k+'_') for c in cols) or self.policy.get('score_column','').startswith(k+'_')];outputs={k:self._engine(k).predict(question,context,answer) for k in needed};row={**specialized_features(outputs),**features(answer,context)}
  return outputs,row,verify(answer,context)
 def analyze(self,question,answer,reference_documents,config=None):
  import numpy as np
  from .learning import calibrated
  baseline,documents,options,validate=imports();start=time.perf_counter();opts=options(config);docs=documents(reference_documents)
  if not isinstance(question,str) or not isinstance(answer,str):raise TypeError('question and answer require strings')
  if not answer.strip() or not any(d['text'].strip() for d in docs):return baseline(question,answer,reference_documents,config)
  if len(answer)+sum(len(d['text']) for d in docs)>2000000:raise ValueError('Input resource limit')
  context='\n\n'.join(d['text'] for d in docs);outputs,row,checks=self.predict_specialized(question,context,answer)
  # Immutable WP3.1 evidence assessments also provide the existing strict contract.
  # One gold-free NLI pass supplies both legacy evidence and any hybrid features.
  if self.active is not None:self.engines[self.active].model.to('cpu');self.active=None
  from truth_guardian_wp3.preparation import prepare_once
  from truth_guardian_wp3.integrity import verify_runtime,verify_models
  from truth_guardian_wp3.scoring import assess
  from truth_guardian_wp32.features import extract
  from unified import UnifiedGuardian,configure_tokenizer
  from pipeline import build_pairs
  configure_tokenizer();os.environ['HF_HOME']=str(ROOT/'runtime/huggingface');verify_runtime();cfg=read(ROOT.parent/'wp3_1/configs/production.v1.json');registry=verify_models(cfg['models']);legacy_cal=read(ROOT.parent/'wp3_1/artifacts/calibrator.v1.json') if cfg['calibrator'] else None
  rid=hashlib.sha256(json.dumps([question,answer,docs],sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:20];prepared=prepare_once(question,answer,docs,rid);pairs=build_pairs(prepared);pred={}
  with UnifiedGuardian(device=self.device,batch_size=opts['batch_size']) as g:
   for model in cfg['models']:
    try:g.load(model);pred[model]=g.engine.infer(pairs)
    finally:g.unload()
  legacy=assess(rid,answer,prepared['claims'],pairs,pred,prepared['n_chunks'],cfg,registry,legacy_cal);legacy['timing']={'total_seconds':time.perf_counter()-start};legacy['document_provenance']=[{'doc_id':d['doc_id'],'sha256':hashlib.sha256(d['text'].encode()).hexdigest()} for d in docs];validate(legacy)
  cols=self.policy.get('feature_columns',[])
  if any(c.startswith('nli_') for c in cols):row.update({'nli_'+k:v for k,v in extract(prepared,pred).items()})
  self.last_features=dict(row);self.last_outputs=outputs
  raw=float(self.classifier.predict_proba(np.array([[row[c] for c in cols]],float))[0,1]) if self.classifier is not None else float(row[self.policy['score_column']]);score=float(calibrated([raw],self.cal)[0]);decision=int(score>=self.policy['threshold']);out=dict(legacy);out.update(method='wp3.4_'+self.name,raw_response_score=raw,calibrated_hallucination_probability=score if self.policy['calibration_method']!='raw' else None,calibration_identity='wp3.4_'+self.policy['calibration_method'] if self.policy['calibration_method']!='raw' else None,threshold=self.policy['threshold'],decision=decision,verdict='hallucination_flagged' if decision else 'not_flagged',score_semantics='Experimental response score; calibration accepted only by separate source-fold evaluation.',decision_semantics='Response detector flag. Localization indicates model suspicion; support/contradiction assessments retain their separate WP3.1 evidence meaning.')
  if legacy['decision']!=decision:out['warnings'].append({'code':'response_claim_aggregation_disagreement','message':'WP3.4 response flag differs from immutable WP3.1 claim pooling; inspect evidence relationships separately.'})
  validate(out)
  localizer=outputs.get('final_token') or outputs.get('final_multitask') or next((p for p in outputs.values() if p.get('tokens')),None);out['wp34']={'schema_version':'truth-guardian-wp3.4/4.0.0','policy':self.name,'policy_lock_sha256':self.lock_sha256,'risk_score':score,'risk_band':'high' if score>=.8 else 'medium' if score>=.4 else 'low','uncertainty':{'threshold_margin':abs(score-self.policy['threshold']),'near_threshold':abs(score-self.policy['threshold'])<.05,'factual_verdict_independent_of_span_risk':True},'hallucinated_spans':[] if localizer is None else localizer['spans'],'typed_verification':checks,'specialized_models':{k:{'engine_identity':p['engine_identity'],'raw_score':p['raw_score'],'status':p['status'],'windows':p['windows']} for k,p in outputs.items()},'legacy_claim_assessments':'Preserved WP3.1 evidence relationships; no fabricated per-claim labels from response score','automated_provenance':True,'human_validation':'not performed','timing_seconds':time.perf_counter()-start};
  import jsonschema
  jsonschema.Draft202012Validator(read(ROOT/'configs/output.schema.v4.json')).validate(out);return out
 def analyze_batch(self,requests,config=None):
  return [self.analyze(r['question'],r['answer'],r['reference_documents'],config) for r in requests]
 def close(self):
  for engine in self.engines.values():engine.close()
  self.engines.clear();self.active=None

def analyze_candidate(question,answer,reference_documents,config=None):
 baseline,_,options,_=imports();opts=options(config)
 import torch
 device=opts['device'];device=('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
 if device=='cuda' and not torch.cuda.is_available():
  if not opts['cpu_fallback']:return baseline(question,answer,reference_documents,config)
  device='cpu'
 worker=None
 try:worker=Candidate(device);return worker.analyze(question,answer,reference_documents,config)
 except (ValueError,RuntimeError,MemoryError,KeyError,OSError) as exc:
  out=baseline(question,answer,reference_documents,config);out['warnings'].append({'code':'wp34_failure_fallback','message':type(exc).__name__+': '+str(exc)});return out
 finally:
  if worker is not None:worker.close()

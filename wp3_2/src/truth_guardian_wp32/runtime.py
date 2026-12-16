"""WP3.2 offline live wrapper;response classification never rewrites claim assessments."""
from __future__ import annotations
import pathlib,sys,os,json,time,hashlib
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[2]
def _wp31():return pathlib.Path(os.environ.get('TRUTH_GUARDIAN_WP31',str(ROOT.parent/'wp3_1'))).resolve()
def _read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig'))
def _hash(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def _imports():
 sys.path.insert(0,str(_wp31()/'src'))
 from truth_guardian_wp3 import analyze as baseline
 from truth_guardian_wp3.runtime import _documents,_options,schema_validate
 from truth_guardian_wp3.integrity import upstream,verify_runtime,verify_models
 return baseline,_documents,_options,schema_validate,upstream,verify_runtime,verify_models

def _verify():
 manifest=_read(ROOT/'configs/runtime_manifest.v1.json')
 for r in manifest['files']:
  base=_wp31() if r['root']=='wp31' else ROOT
  if not (base/r['path']).is_file() or _hash(base/r['path'])!=r['sha256']:raise ValueError('WP3.2artifactintegrity:'+r['path'])
 registry_path=ROOT/'configs/model_registry.v1.json';lock=ROOT/'artifacts/promotion_lock.json'
 if lock.exists() and _read(lock)['registry_sha256']!=_hash(registry_path):raise ValueError('WP3.2 registry integrity mismatch')
 registry=_read(registry_path)
 if registry['recommended_default'] not in {'wp3.1','wp3.2'} or registry['fallback']!='wp3.1':raise ValueError('Invalid WP3.2 deployment policy')
 return registry

def analyze(question,answer,reference_documents,config=None):
 baseline,*_= _imports()
 try:registry=_verify()
 except (ValueError,OSError) as e:
  out=baseline(question,answer,reference_documents,config);out['warnings'].append({'code':'wp32_artifact_fallback','message':str(e)+';stableWP3.1used'});return out
 if registry['recommended_default']=='wp3.1':
  out=baseline(question,answer,reference_documents,config);out['model_identity']['deployment']={'registry_version':registry['version'],'default':'wp3.1','fallback':'wp3.1'};return out
 return _analyze_candidate(question,answer,reference_documents,config)

def _analyze_candidate(question,answer,reference_documents,config=None):
 baseline,documents,options,schema_validate,upstream,verify_runtime,verify_models=_imports();start=time.perf_counter()
 try:
  _verify();opts=options(config)
  if not isinstance(question,str) or not isinstance(answer,str):return baseline(question,answer,reference_documents,config)
  docs=documents(reference_documents)
  if not answer.strip() or len(answer)+sum(len(d['text']) for d in docs)>2000000:return baseline(question,answer,reference_documents,config)
  verify_runtime();basecfg=_read(_wp31()/'configs/production.v1.json');reg=verify_models(basecfg['models']);basecal=_read(_wp31()/basecfg['calibrator']) if basecfg['calibrator'] else None
  sys.path.insert(0,str(upstream()/'src'))
  from unified import UnifiedGuardian
  from pipeline import build_pairs
  from truth_guardian_wp3.preparation import prepare_once
  from truth_guardian_wp3.scoring import assess
  from .features import extract
  import torch,joblib
  os.environ['HF_HOME']=str(ROOT/'runtime/huggingface');torch.set_num_threads(4)
  device=opts['device'];warnings=[]
  if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
  if device=='cuda' and not torch.cuda.is_available():
   if not opts['cpu_fallback']:return baseline(question,answer,reference_documents,config)
   device='cpu';warnings.append({'code':'cpu_fallback','message':'CUDAunavailable;CPUused'})
  rid=hashlib.sha256(json.dumps([question,answer,docs],sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:20];preds={};times={}
  with UnifiedGuardian(device=device,batch_size=opts['batch_size']) as g:
   prepared=prepare_once(question,answer,docs,rid);pairs=build_pairs(prepared)
   for m in basecfg['models']:
    t=time.perf_counter()
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    try:
     g.load(m);preds[m]=g.engine.infer(pairs);actual=g.engine.device
     if actual!=device and not opts['cpu_fallback']:raise RuntimeError('DisallowedCPUfallback')
     if actual!=device:warnings.append({'code':'cpu_fallback','message':'Model engine recovered to CPU.'})
     times[m]={'seconds_including_load':time.perf_counter()-t,'device':actual,'peak_cuda_allocated':torch.cuda.max_memory_allocated() if device=='cuda' else 0,'engine':g.engine.metadata()}
    finally:g.unload()
   out=assess(rid,answer,prepared['claims'],pairs,preds,prepared['n_chunks'],basecfg,reg,basecal)
  f=extract(prepared,preds);policy=_read(ROOT/'configs/candidate_policy.v1.json');schema=_read(ROOT/policy['feature_schema']);values=np.array([[f[n] for n in schema['features']]],dtype=float);meta=joblib.load(ROOT/policy['model_file']);t=time.perf_counter();raw=float(meta.predict_proba(values)[0,1]) if f['baseline_assessable'] else None;cal=joblib.load(ROOT/policy['calibrator_file']);prob=None
  if raw is not None and cal is not None:prob=float(cal.predict_proba([[raw]])[0,1]) if policy['calibration_method']=='logistic' else float(cal.predict([raw])[0])
  old_decision=out['decision'];decision=None if raw is None else int(raw>=policy['threshold']);out.update(method='wp3.2_'+policy['family'],raw_response_score=raw,calibrated_hallucination_probability=prob,calibration_identity=None if cal is None else 'wp3.2_'+policy['calibration_method'],threshold=policy['threshold'],decision=decision,verdict=None if decision is None else 'hallucination_flagged' if decision else 'not_flagged',score_semantics='Uncalibratedresponse-meta-classifierscore;separatecalibratedprobabilitywhenaccepted',decision_semantics='Response-levellearnedclassification;claimverdictsremainseparateevidenceassessments')
  out['model_identity']['meta_classifier']={'family':policy['family'],'model_sha256':policy['model_sha256'],'feature_version':schema['version'],'policy_sha256':_hash(ROOT/'configs/candidate_policy.v1.json'),'scope':'response_only','baseline_response_decision':old_decision}
  out['warnings']+=warnings
  if warnings and out['analysis_status']=='complete':out['analysis_status']='partial';out['coverage']['analysis_complete']=False
  if decision!=old_decision:out['warnings'].append({'code':'response_claim_aggregation_disagreement','message':'Responsemeta-classifierdecisiondiffersfrombaselineclaimpooling;claimverdictsnotrewritten'})
  out['timing']={'total_seconds':time.perf_counter()-start,'models':times,'meta_prediction_seconds':time.perf_counter()-t};out['document_provenance']=[{'doc_id':d['doc_id'],'sha256':hashlib.sha256(d['text'].encode()).hexdigest()} for d in docs]
  return schema_validate(out)
 except Exception as e:
  out=baseline(question,answer,reference_documents,config);out['warnings'].append({'code':'wp32_failure_fallback','message':type(e).__name__+':'+str(e)+';stableWP3.1used'});return out

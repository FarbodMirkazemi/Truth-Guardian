"""Public offline live backend; no request prediction-table lookup."""
from __future__ import annotations
import os,sys,json,time,hashlib,gc
from .integrity import ROOT,upstream,read,verify_runtime,verify_models
from .validation import ValidationFailure,config as validate_config,unique
from .scoring import assess

def schema_validate(result):
 import jsonschema
 json.dumps(result,allow_nan=False)
 jsonschema.Draft202012Validator(read(ROOT/'configs/output.schema.v2.json')).validate(result)
 return result

def _options(c):
 c={} if c is None else c
 if not isinstance(c,dict) or set(c)-{'device','batch_size','cpu_fallback'}:raise ValidationFailure('unsupported_configuration','Only device,batch_size,cpu_fallback are runtime options')
 if c.get('device','auto') not in ['auto','cpu','cuda']:raise ValidationFailure('invalid_device','Choose auto,cpu,cuda')
 b=c.get('batch_size',4)
 if type(b) is not int or not 1<=b<=32:raise ValidationFailure('invalid_batch_size','batch_size must be integer1..32')
 if type(c.get('cpu_fallback',True)) is not bool:raise ValidationFailure('unsupported_configuration','cpu_fallback must be boolean')
 return {'device':c.get('device','auto'),'batch_size':b,'cpu_fallback':c.get('cpu_fallback',True)}

def _documents(d):
 if isinstance(d,str):return [{'doc_id':'0','text':d}]
 if not isinstance(d,list):raise ValidationFailure('invalid_input','reference_documents must be text or list')
 out=[]
 for i,x in enumerate(d):
  if isinstance(x,str):x={'doc_id':str(i),'text':x}
  if not isinstance(x,dict) or set(x)!={'doc_id','text'} or not isinstance(x['text'],str) or not isinstance(x['doc_id'],str):raise ValidationFailure('invalid_input','Documents require only string doc_id,text')
  out.append(x)
 unique(out,'doc_id');return out

def analyze(question,answer,reference_documents,config=None):
 """Verify a supplied answer. Returns version2 strict JSON data,including typed failures."""
 start=time.perf_counter();rid=hashlib.sha256(json.dumps([question,answer,reference_documents],sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()[:20]
 cfg=None;registry={};stats={};warnings=[]
 try:
  options=_options(config)
  if not isinstance(question,str) or not isinstance(answer,str):raise ValidationFailure('invalid_input','question and answer must be strings')
  docs=_documents(reference_documents)
  if len(answer)+sum(len(d['text']) for d in docs)>2_000_000:raise ValidationFailure('input_resource_limit','Two million character request limit')
  verify_runtime();cfg=validate_config(read(ROOT/'configs/production.v1.json'));registry=verify_models(cfg['models']);cal=read(ROOT/'artifacts/calibrator.v1.json') if cfg['calibrator'] else None
  if not answer.strip():return schema_validate(assess(rid,answer,[],[],{},0,cfg,registry,cal))
  sys.path.insert(0,str(upstream()/'src'))
  from unified import UnifiedGuardian
  from pipeline import build_pairs
  import torch
  os.environ['HF_HOME']=str(ROOT/'runtime/huggingface');torch.set_num_threads(4)
  device=options['device']
  if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
  if device=='cuda' and not torch.cuda.is_available():
   if not options['cpu_fallback']:raise ValidationFailure('device_unavailable','CUDA unavailable and CPU fallback disabled')
   device='cpu';warnings.append({'code':'cpu_fallback','message':'CUDA unavailable;explicit CPU fallback used.'})
  predictions={}
  with UnifiedGuardian(device=device,batch_size=options['batch_size']) as g:
   from .preparation import prepare_once
   prepared=prepare_once(question,answer,docs,rid);pairs=build_pairs(prepared)
   for m in cfg['models']:
    t=time.perf_counter()
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    try:
     g.load(m);predictions[m]=g.engine.infer(pairs);actual=g.engine.device
     if actual!=device and not options['cpu_fallback']:raise ValidationFailure('device_failure','Engine required fallback but fallback disabled')
     if actual!=device:warnings.append({'code':'cpu_fallback','message':'Model engine recovered to CPU.'})
     stats[m]={'seconds_including_load':time.perf_counter()-t,'device':actual,'peak_cuda_allocated':torch.cuda.max_memory_allocated() if device=='cuda' else 0,'engine':g.engine.metadata()}
    except (RuntimeError,MemoryError) as e:
     if device=='cuda' and options['cpu_fallback']:
      g.unload();g.device='cpu';g.load(m);predictions[m]=g.engine.infer(pairs);warnings.append({'code':'cpu_fallback','message':'CUDA model failure recovered on CPU.'});stats[m]={'seconds_including_load':time.perf_counter()-t,'device':'cpu','recovered':True}
     else:raise ValidationFailure('resource_failure',str(e))
    finally:g.unload()
   result=assess(rid,answer,prepared['claims'],pairs,predictions,prepared['n_chunks'],cfg,registry,cal)
  result['warnings']+=warnings
  if warnings and result['analysis_status']=='complete':result['analysis_status']='partial';result['coverage']['analysis_complete']=False
  result['timing']={'total_seconds':time.perf_counter()-start,'models':stats};result['document_provenance']=[{'doc_id':d['doc_id'],'sha256':hashlib.sha256(d['text'].encode()).hexdigest()} for d in docs]
  return schema_validate(result)
 except (ValidationFailure,ValueError,TypeError,KeyError,OSError,RuntimeError,ImportError) as e:
  fallback=cfg or {'name':'unavailable','models':[],'weights':[],'pool':'max','threshold':.5,'quality':False,'uncertain':False}
  result=assess(rid,answer if isinstance(answer,str) else '',[],[],{},0,fallback,registry)
  result.update(analysis_status='failed',errors=[{'code':getattr(e,'code','processing_error'),'message':str(e)}],abstention_reasons=[getattr(e,'code','processing_error')],timing={'total_seconds':time.perf_counter()-start},document_provenance=[])
  return schema_validate(result)

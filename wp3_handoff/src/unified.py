"""Thin offline integration over frozen WP1/WP2/WP2.1 implementations; no WP3 method."""
from handoff_utils import *
import gc,collections,numpy as np,torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from truth_guardian_model.nli import NLIEngine,label_mapping
from truth_guardian_model.common import identity
from truth_guardian_model.inputs import candidates,source_id
from truth_guardian_model.decisions import decide_claim,aggregate_response
from truth_guardian.pipeline import TruthGuardianDataPipeline
from truth_guardian import tokenization
from pipeline import variant,build_pairs
from portable import shared_claim

def configure_tokenizer():
    if not getattr(configure_tokenizer,'tokenizer',None):configure_tokenizer.tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/encoder',local_files_only=True,use_fast=True)
    tokenization.encoder_tokenizer=lambda:configure_tokenizer.tokenizer

class LocalEngine(NLIEngine):
    def __init__(self,condition,device=None,batch_size=16):
        reg=read(ROOT/'MODEL_REGISTRY.json')['conditions'];self.cfg=reg[condition];cfg=self.cfg;self.key=cfg['asset'];self.model_id=cfg['model_id'];self.revision=cfg['revision'];self.batch_size=batch_size
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.startswith('cuda') and not torch.cuda.is_available():self.device='cpu'
        large=self.key=='large';self.mixed=self.device.startswith('cuda') and not large;t=time.perf_counter();path=ROOT/cfg['checkpoint_directory']
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
        self.model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16 if large and self.device.startswith('cuda') else torch.float32).to(self.device).eval();self.mapping=label_mapping(self.model.config)
        self.max_tokens=min(512,int(self.tokenizer.model_max_length),self.model.config.max_position_embeddings-(2 if self.model.config.model_type=='roberta' else 0));self.parameters=sum(p.numel() for p in self.model.parameters());self.loading_seconds=time.perf_counter()-t
        self.identity=hashlib.sha256(json.dumps([self.model_id,self.revision,'fp16-native-v1',self.max_tokens]).encode()).hexdigest() if large and self.device=='cuda' else identity({'model_id':self.model_id,'revision':self.revision,'mapping':self.mapping,'max_tokens':self.max_tokens,'mixed':self.mixed,'version':'1.0.0'})
        if cfg['adapter']:
            path=ROOT/cfg['adapter']['path'];assert sha(path)==cfg['adapter']['sha256'];obj=torch.load(path,map_location='cpu',weights_only=True);assert obj['base_revision']==self.revision
            loaded=self.model.load_state_dict(obj['state_dict'],strict=False);assert not loaded.unexpected_keys;self.identity=hashlib.sha256((self.identity+sha(path)).encode()).hexdigest()
    def infer(self,pairs):
        out=super().infer(pairs)
        for r in out:r['native_label_scores']={label:r[label+'_score'] for label in ['entailment','contradiction','neutral']} if r['inference_status']=='ok' else None
        return out

class UnifiedGuardian:
    def __init__(self,device=None,batch_size=16):
        self.device=device;self.batch_size=batch_size;self.engine=None;self.active=None;self.semantic=None;configure_tokenizer()
    def unload(self):
        self.engine=None;self.semantic=None;self.active=None;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    def __enter__(self):return self
    def __exit__(self,*args):self.unload()
    def load(self,condition):
        registry=read(ROOT/'MODEL_REGISTRY.json')['conditions']
        if condition not in registry:raise ValueError('Unknown model condition; choose '+', '.join(registry))
        if self.active!=condition:
            self.unload()
            if condition=='similarity':
                from truth_guardian.retrieval.semantic import SemanticRetriever
                self.semantic=SemanticRetriever('sentence-transformers',str(ROOT/'models/encoder'),device=self.device or ('cuda' if torch.cuda.is_available() else 'cpu'),batch_size=16)
            else:self.engine=LocalEngine(condition,self.device,self.batch_size)
            self.active=condition
        return registry[condition]
    def prepare(self,request,condition):
        allowed={'sample_id','question','answer','response','reference_context','documents','task_type'}
        if set(request)-allowed:raise ValueError('Unsupported inference keys (labels/features must be separate): '+str(sorted(set(request)-allowed)))
        answer=request.get('answer',request.get('response'));docs=request.get('documents',request.get('reference_context'))
        if docs is None:raise ValueError('reference_context or documents is required')
        r=TruthGuardianDataPipeline(retriever='bm25').process(request.get('question',''),answer,docs,task_type=request.get('task_type'),sample_id=request.get('sample_id'),top_k=10)
        return variant(r,'enhanced') if read(ROOT/'MODEL_REGISTRY.json')['conditions'][condition]['pipeline']=='enhanced' else r
    def process(self,request,condition='enhanced_large'):
        cfg=self.load(condition);r=self.prepare(request,condition);return self.infer_prepared(r,condition,cfg)
    def infer_prepared(self,r,condition,cfg=None):
        cfg=cfg or self.load(condition);start=time.perf_counter();rule=cfg['historical_rule'];pred=[];claims=[]
        if condition=='similarity':
            from truth_guardian.schema import Chunk,Claim
            chunks=[Chunk(**e) for e in r['chunks']];qs=[Claim(c['claim_id'],r['sample_id'],c['idx'],c['contextualized_text'],c['start'],c['end']) for c in r['claims'] if c['is_checkable']]
            if chunks:self.semantic.prepare(chunks,qs)
            values=[]
            for c in r['claims']:
                ranked=c.get('rankings',{}).get('bm25',[])[:3];sim=[]
                if c['is_checkable'] and ranked:
                    q=Claim(c['claim_id'],r['sample_id'],0,c['contextualized_text'],0,len(c['contextualized_text']));sim=self.semantic.score(q,[Chunk(**{k:e[k] for k in Chunk.__dataclass_fields__ if k in e}) for e in ranked]).tolist()
                    for e,s in zip(ranked,sim):pred.append({'response_id':r['sample_id'],'claim_id':c['claim_id'],'evidence_id':e['chunk_id'],'evidence_ids':[e['chunk_id']],'candidate_kind':'pair','cosine_similarity':s,'native_label_scores':None,'raw_logits':None,'entailment_score':None,'contradiction_score':None,'neutral_score':None,'inference_status':'ok','risk_score':None,'model_id':cfg['model_id'],'model_revision':cfg['revision'],'truncated':False})
                    value=max(sim) if rule['variant']=='max' else float(np.mean(sorted(sim,reverse=True)[:3])) if rule['variant']=='top3_mean' else float(np.mean(sim));values.append(1-value)
                claims.append({**c,'verdict':None,'confidence':None,'risk_score':None,'operational_state':'similarity_only' if sim else 'non_checkable_or_missing_evidence','evidence':ranked})
            score=float(np.mean(values)) if values else None
        else:
            pred=self.engine.infer(build_pairs(r));by=collections.defaultdict(list)
            for p in pred:p['operational_retrieval_method']=cfg['retrieval'];p['risk_score']=None;by[p['claim_id']].append(p)
            for c in r['claims']:
                d=decide_claim(c,by[c['claim_id']],r['n_chunks'],threshold=rule.get('claim_threshold',.5));claims.append(shared_claim(d,r['chunks'],c.get('rankings',{}).get('bm25',[])))
            score=aggregate_response(claims,rule['aggregation'])['provisional_detection_score']
        threshold=rule.get('response_threshold',rule.get('threshold'));return {'schema_version':'1.0.0','model_condition':condition,'sample_id':r['sample_id'],'source_id':source_id(r),'claims':claims,'raw_predictions':pred,'historical_response_prediction':{'provisional_detection_score':score,'threshold':threshold,'prediction':None if score is None else int(score>=threshold),'status':'abstain' if score is None else 'ok','semantics':'frozen historical heuristic; uncalibrated; not WP3 risk','risk_score':None},'latency_ms':(time.perf_counter()-start)*1000,'engine':self.engine.metadata() if self.engine else {'model_id':cfg['model_id'],'native_output':'cosine_similarity'},'risk_score':None}
    def process_many(self,request,conditions):
        for c in conditions:
            yield self.process(request,c);self.unload()

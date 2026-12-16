"""Reusable WP1+WP2 online inference; no gold input and no final WP3 score."""
import threading
from collections import defaultdict
import numpy as np
from truth_guardian.pipeline import TruthGuardianDataPipeline
from truth_guardian.retrieval.semantic import SemanticRetriever
from truth_guardian.schema import Chunk,Claim
from .common import ROOT,WP1,read_json
from .nli import NLIEngine
from .inputs import candidates
from .decisions import decide_claim,aggregate_response

def validate_prediction(result):
    if result['model_schema_version']!='1.0.0':raise ValueError('model schema version')
    for c in result['claims']:
        if c['risk_score'] is not None:raise ValueError('WP3 risk score unavailable')
        if c['verdict'] not in (None,'supported','contradicted','unsupported'):raise ValueError('invalid claim verdict')
        if c['confidence'] is not None and not 0<=c['confidence']<=1:raise ValueError('invalid confidence')
        for p in c['evidence_nli']:
            if p['claim_id']!=c['claim_id'] or p['response_id']!=result['sample_id']:raise ValueError('prediction alignment')
            if p['truncated']:raise ValueError('truncated input')
            if p['inference_status']=='ok':
                scores=[p[k+'_score'] for k in ('entailment','contradiction','neutral')]
                if not all(np.isfinite(scores)) or abs(sum(scores)-1)>1e-5:raise ValueError('invalid model scores')
                if p['token_count']>p['max_tokens']:raise ValueError('overlength input inferred')
    return result

class TruthGuardianModelPipeline:
    def __init__(self,model_key=None,device=None,batch_size=None):
        selected=read_json(ROOT/'configs/selection.json') if (ROOT/'configs/selection.json').exists() else {}
        self.key=model_key or selected.get('selected_model','minilm');self.config=selected.get('models',{}).get(self.key,{'claim_threshold':.8,'response_threshold':.5,'aggregation':'max'})
        protocol=read_json(ROOT/'configs/protocol.json');self.top_k=protocol['top_k']
        self.data=TruthGuardianDataPipeline(retriever='bm25');self.nli=NLIEngine(self.key,device=device,batch_size=batch_size or protocol['batch_size'])
        meta=read_json(WP1/'manifests/model.json');self.semantic=SemanticRetriever('sentence-transformers',meta['local_path'],revision=meta['revision'],device=self.nli.device)
        self._lock=threading.RLock()
    def process(self,question,answer,documents,sample_id=None):
        with self._lock:
            r=self.data.process(question,answer,documents,top_k=self.top_k,sample_id=sample_id)
            chunks=[Chunk(**e) for e in r['chunks']];queries=[Claim(c['claim_id'],r['sample_id'],c['idx'],c['contextualized_text'],c['start'],c['end']) for c in r['claims'] if c['is_checkable']]
            if chunks:self.semantic.prepare(chunks,queries)
            pairs=candidates(r,top_k=self.top_k);chunk_map={e.chunk_id:e for e in chunks}
            for p in pairs:
                q=Claim(p['claim_id'],r['sample_id'],0,p['hypothesis'],0,len(p['hypothesis']))
                p['semantic_similarity']=float(np.mean(self.semantic.score(q,[chunk_map[i] for i in p['evidence_ids']])))
                p['semantic_similarity_semantics']='mean component cosine for groups; direct cosine for individual evidence'
            outputs=self.nli.infer(pairs);by_claim=defaultdict(list)
            for p in outputs:by_claim[p['claim_id']].append(p)
            for c in r['claims']:
                decision=decide_claim(c,by_claim[c['claim_id']],r['n_chunks'],self.config['claim_threshold'])
                c.update(decision);c['evidence_nli']=by_claim[c['claim_id']]
            summary=aggregate_response(r['claims'],self.config['aggregation']);score=summary['provisional_detection_score']
            r.update(model_schema_version='1.0.0',model=self.nli.metadata(),response_assessment={**summary,'provisional_hallucination_prediction':None if score is None else bool(score>=self.config['response_threshold']),'threshold':self.config['response_threshold']})
            return validate_prediction(r)

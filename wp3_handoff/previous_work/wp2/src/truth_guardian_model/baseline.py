"""Cosine baseline; does not distinguish entailment from contradiction."""
import numpy as np
from .common import ROOT,WP1,read_json,fingerprint

class SimilarityStore:
    def __init__(self,responses,cache_name=None):
        from truth_guardian.retrieval.semantic import SemanticRetriever
        from truth_guardian.schema import Chunk
        texts={}
        for r in responses:
            for e in r['chunks']:texts.setdefault(e['text'],None)
            for c in r['claims']:
                if c['is_checkable']:texts.setdefault(c['contextualized_text'],None)
        self.texts=list(texts);self.rows={t:i for i,t in enumerate(texts)};meta=read_json(WP1/'manifests/model.json')
        sem=SemanticRetriever('sentence-transformers',meta['local_path'],ROOT/'.cache/embeddings',revision=meta['revision'],device='cuda')
        cf=sem._cache_file(self.texts);old=WP1/'.cache/embeddings'/cf.name
        if old.exists() and old.with_suffix('.json').exists():
            expected=read_json(old.with_suffix('.json'))['sha256']
            if fingerprint(old)!=expected:raise ValueError('WP1 embedding cache changed')
            self.mat=np.load(old,mmap_mode='r',allow_pickle=False);self.reused_wp1=True
        else:
            chunks=[Chunk(str(i),'s',0,t,None,None) for i,t in enumerate(self.texts)];sem.prepare(chunks);self.mat=sem._mat;self.reused_wp1=False
        if self.mat.shape!=(len(self.texts),384):raise ValueError('embedding matrix shape')
        self.model_id=meta['model_id'];self.revision=meta['revision']
    def similarity(self,hypothesis,evidence_text):
        return float(self.mat[self.rows[hypothesis]]@self.mat[self.rows[evidence_text]])
    def score_claim(self,claim,evidence):
        values=[self.similarity(claim['contextualized_text'],e['text']) for e in evidence]
        return {'similarities':values,'maximum':max(values) if values else None,'mean':float(np.mean(values)) if values else None,'top3_mean':float(np.mean(sorted(values,reverse=True)[:3])) if values else None}

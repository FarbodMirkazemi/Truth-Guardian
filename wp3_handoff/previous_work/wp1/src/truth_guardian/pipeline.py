"""WP1 v2 operational preparation: no gold annotations enter this API."""
from dataclasses import asdict
import hashlib, json, threading, copy
from pathlib import Path
import numpy as np
from .config import Settings
from .chunking import chunk_context, infer_task_type
from .claim_extraction import extract_claims
from .schema import Chunk, Claim
from .retrieval import BM25Retriever, SemanticRetriever, rrf_fuse
from .tokenization import count_tokens
SCHEMA_VERSION='2.0.0'

def validate_result(result):
    if result.get('schema_version')!=SCHEMA_VERSION: raise ValueError('schema version')
    ids=set(); chunks={c['chunk_id']:c for c in result['chunks']}
    if len(chunks)!=len(result['chunks']):raise ValueError('duplicate chunk ID')
    docs={d['doc_id']:d['text'] for d in result['documents']}
    for chunk in chunks.values():
        if chunk['source_id'] not in docs:raise ValueError('unknown source document')
        if chunk['token_count']>result['processing']['settings']['chunk_max_tokens']:raise ValueError('chunk over budget')
        if chunk['start'] is not None:
            if docs[chunk['source_id']][chunk['start']:chunk['end']]!=chunk['text']:raise ValueError('chunk source mismatch')
        elif not chunk['field_path']:raise ValueError('structured provenance missing')
    for c in result['claims']:
        if c['claim_id'] in ids:raise ValueError('duplicate claim ID')
        ids.add(c['claim_id'])
        for k in ('claim_id','verdict','evidence','confidence','risk_score','source_spans','is_checkable'):
            if k not in c:raise ValueError('missing '+k)
        if any(c[k] is not None for k in ('verdict','confidence','risk_score')):raise ValueError('WP2/3 unavailable')
        for s in c['source_spans']:
            if not 0<=s['start']<s['end']<=len(result['answer']) or result['answer'][s['start']:s['end']]!=s['text']:raise ValueError('source span mismatch')
        for e in c['evidence']:
            if e['chunk_id'] not in chunks or not np.isfinite(e['score']):raise ValueError('invalid evidence')
            if e['text']!=chunks[e['chunk_id']]['text']:raise ValueError('evidence content mismatch')
        if not c['is_checkable'] and c['evidence']:raise ValueError('noncheckable evidence')
    return result

class TruthGuardianDataPipeline:
    def __init__(self,cfg=None,retriever='bm25',semantic=None):
        if retriever not in ('bm25','semantic','hybrid','random'):raise ValueError('explicit retriever required')
        self.cfg=cfg or Settings();self.mode=retriever;self.sem=semantic;self._lock=threading.RLock()
        if retriever in ('semantic','hybrid') and self.sem is None:
            meta=json.loads((Path(__file__).resolve().parents[2]/'manifests/model.json').read_text())
            self.sem=SemanticRetriever('sentence-transformers',meta['local_path'],revision=meta['revision'])

    def prepare_inputs(self,question,answer,documents,task_type=None,sample_id=None):
        if not isinstance(question,str) or not isinstance(answer,str):raise TypeError('question and answer must be text')
        if not answer.strip():raise ValueError('answer must not be empty')
        if isinstance(documents,str):docs=[{'doc_id':'0','text':documents}]
        elif isinstance(documents,(list,tuple)):
            docs=[{'doc_id':str(i),'text':d} if isinstance(d,str) else dict(d) if isinstance(d,dict) else None for i,d in enumerate(documents)]
        else:raise TypeError('documents must be text or a list')
        if any(d is None or not isinstance(d.get('text'),str) or not isinstance(d.get('doc_id'),str) for d in docs):raise ValueError('documents require string doc_id and text')
        if len({d['doc_id'] for d in docs})!=len(docs):raise ValueError('duplicate document ID')
        if len(answer)+sum(len(d['text']) for d in docs)>2_000_000:raise ValueError('request exceeds two million characters')
        sid=sample_id or hashlib.sha256(json.dumps([question,answer,docs],sort_keys=True).encode()).hexdigest()[:20]
        if not isinstance(sid,str) or not sid:raise ValueError('sample_id must be nonempty text')
        tt=task_type or infer_task_type('\n\n'.join(d['text'] for d in docs),question)
        if tt not in ('QA','Summary','Data2txt'):raise ValueError('invalid task type')
        chunks=[]
        for i,d in enumerate(docs):
            for c in chunk_context(d['text'],sid,tt,self.cfg,question):
                c.chunk_id=f'{sid}_d{i}_k{len(chunks)}';c.doc_id=i;c.source_id=d['doc_id']
                c.provenance.update(document_id=d['doc_id'],document_sha256=hashlib.sha256(d['text'].encode()).hexdigest())
                chunks.append(c.to_dict())
        claims=[]
        for c in extract_claims(answer,sid,self.cfg):
            rec=c.to_dict();rec['claim_text']=rec.pop('text')
            rec.update(verdict=None,evidence=[],confidence=None,risk_score=None)
            if count_tokens(rec['contextualized_text'])>256:rec['uncertainty'].append('embedding_query_mean_of_windows')
            claims.append(rec)
        return {'schema_version':SCHEMA_VERSION,'sample_id':sid,'question':question,'answer':answer,'original_answer':answer,'task_type':tt,'documents':docs,'chunks':chunks,'claims':claims,'n_chunks':len(chunks),'retriever':self.mode,'processing':{'extractor':'conservative_clauses_v2','settings':asdict(self.cfg),'missing_documents':not any(d['text'].strip() for d in docs)}}

    def retrieve(self,result,top_k=None,methods=None):
        result=copy.deepcopy(result);methods=list(methods or [self.mode]);k=self.cfg.export_topk if top_k is None else top_k
        if not isinstance(k,int) or isinstance(k,bool) or k<1 or k>100:raise ValueError('top_k must be 1..100')
        chunks=[Chunk(**c) for c in result['chunks']]
        bm=BM25Retriever(self.cfg.bm25_k1,self.cfg.bm25_b,'local');bm.prepare(chunks)
        for c in result['claims']:
            c['rankings']={}
            if not c['is_checkable'] or not chunks:
                c['evidence_status']='non_checkable' if not c['is_checkable'] else 'missing_evidence';continue
            q=Claim(c['claim_id'],result['sample_id'],c['idx'],c['contextualized_text'],c['start'],c['end'])
            scores={'bm25':bm.score(q,chunks)}
            if any(m in methods for m in ('semantic','hybrid')):
                if self.sem is None:raise ValueError('semantic encoder required')
                scores['semantic']=self.sem.score(q,chunks)
                scores['hybrid']=rrf_fuse([scores['bm25'],scores['semantic']],self.cfg.hybrid_weights,self.cfg.rrf_k)
            rng=np.random.default_rng(int(hashlib.sha256((str(self.cfg.seed)+c['claim_id']).encode()).hexdigest()[:16],16))
            scores['random']=rng.random(len(chunks))
            for method in methods:
                if method not in scores:raise ValueError('unknown retriever')
                c['rankings'][method]=[{**chunks[j].to_dict(),'score':float(scores[method][j]),'rank':rank,'retriever':method} for rank,j in enumerate(np.argsort(-scores[method],kind='stable')[:k],1)]
            c['evidence']=c['rankings'][self.mode];c['evidence_status']='retrieved_not_verified'
        return validate_result(result)

    def process(self,question,answer,documents,task_type=None,top_k=None,sample_id=None):
        with self._lock:
            r=self.prepare_inputs(question,answer,documents,task_type,sample_id)
            if self.sem is not None:
                cs=[Chunk(**c) for c in r['chunks']]
                qs=[Claim(c['claim_id'],r['sample_id'],c['idx'],c['contextualized_text'],c['start'],c['end']) for c in r['claims'] if c['is_checkable']]
                if cs:self.sem.prepare(cs,qs)
            return self.retrieve(r,top_k)

"""One enhanced extraction pass,reusing original chunking and retrieval primitives."""
import hashlib
import numpy as np
from .integrity import upstream,read

def prepare_once(question,answer,documents,request_id):
 from truth_guardian.config import Settings
 from truth_guardian.chunking import chunk_context,infer_task_type
 from truth_guardian.pipeline import validate_result
 from extraction import extract
 from retrieval import rankings
 cfg=Settings();task=infer_task_type('\n\n'.join(d['text'] for d in documents),question);chunks=[]
 for i,d in enumerate(documents):
  for chunk in chunk_context(d['text'],request_id,task,cfg,question):
   chunk.chunk_id=f'{request_id}_d{i}_k{len(chunks)}';chunk.doc_id=i;chunk.source_id=d['doc_id'];chunk.provenance.update(document_id=d['doc_id'],document_sha256=hashlib.sha256(d['text'].encode()).hexdigest());chunks.append(chunk.to_dict())
 claims=extract(answer,request_id);method=read(upstream()/'previous_work/wp2_1/configs/selected_retrieval.json')['method']
 for c in claims:
  c['rankings']={'bm25':[]}
  if c['is_checkable'] and chunks:
   values=rankings(c['contextualized_text'],chunks)[method];order=np.argsort(-values,kind='stable')[:10];c['rankings']['bm25']=[{**chunks[j],'score':float(values[j]),'rank':n+1,'retriever':method} for n,j in enumerate(order)];c['evidence']=c['rankings']['bm25'][:3]
 r={'schema_version':'2.0.0','sample_id':request_id,'question':question,'answer':answer,'original_answer':answer,'task_type':task,'documents':documents,'chunks':chunks,'claims':claims,'n_chunks':len(chunks),'retriever':'bm25','processing':{'extractor':'wp2.1_answer_only_single_pass','settings':__import__('dataclasses').asdict(cfg),'retriever':method,'missing_documents':not any(d['text'].strip() for d in documents)}}
 return validate_result(r)

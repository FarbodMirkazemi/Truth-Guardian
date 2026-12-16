"""Construct operational candidates without annotation access."""
from .common import identity

def source_id(response):return identity([(d['doc_id'],d['text']) for d in response['documents']])
def candidates(response,retriever='bm25',top_k=3,include_group=True,full_context=False):
    if not isinstance(top_k,int) or top_k<1:raise ValueError('invalid top K')
    by_id={e['chunk_id']:e for e in response['chunks']};out=[]
    for claim in response['claims']:
        if not claim['is_checkable']:continue
        if full_context:
            selections=[([c['chunk_id'] for c in response['chunks']],None)] if response['chunks'] else []
        else:
            rankings=claim.get('rankings',{}).get(retriever)
            if rankings is None:
                if retriever==response.get('retriever'):rankings=claim['evidence']
                else:raise ValueError('requested retrieval rankings unavailable')
            selections=[([e['chunk_id']],e) for e in rankings[:top_k]]
            unique=[];seen=set()
            for ids,e in selections:
                text=by_id[ids[0]]['text']
                if text not in seen:seen.add(text);unique.extend(ids)
            if include_group and len(unique)>1:selections.append((unique,None))
        for ids,ranking in selections:
            evidence=[by_id[i] for i in ids]
            premise='\n'.join(d['text'] for d in response['documents']) if full_context else '\n'.join(e['text'] for e in evidence)
            group=identity(ids)[:20] if len(ids)>1 or full_context else None
            p={'response_id':response['sample_id'],'source_id':source_id(response),'source_id_kind':'derived_reference_hash','claim_id':claim['claim_id'],'claim_text':claim['claim_text'],'claim_spans':claim['source_spans'],'extraction_uncertainty':claim['uncertainty'],'evidence_id':ids[0] if group is None else None,'evidence_ids':ids,'evidence_group_id':group,'evidence_text':premise,'evidence_offsets':[{'evidence_id':e['chunk_id'],'source_id':e['source_id'],'start':e['start'],'end':e['end'],'field_path':e['field_path']} for e in evidence],'retrieval_method':'full_context' if full_context else retriever,'retrieval_rank':ranking['rank'] if ranking else None,'retrieval_score':ranking['score'] if ranking else None,'premise':premise,'hypothesis':claim['contextualized_text'] or claim['claim_text'],'candidate_kind':'group' if group else 'pair','all_chunks_examined':len(set(ids))==len(by_id)}
            p['candidate_id']=identity({k:p[k] for k in ('response_id','claim_id','evidence_ids','premise','hypothesis','retrieval_method')})
            out.append(p)
    return out

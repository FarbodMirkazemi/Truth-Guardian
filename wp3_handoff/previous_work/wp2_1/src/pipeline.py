"""WP2.1 operational candidates; no annotation/target inputs or WP3 scoring."""
import copy
import numpy as np
from common import *
from extraction import extract
from retrieval import rankings
from truth_guardian_model.inputs import candidates
from truth_guardian_model.common import identity
def enhanced(response,method='structured_bm25'):
    r=copy.deepcopy(response);r['claims']=extract(r['answer'],r['sample_id']);r['retriever']='bm25'
    for c in r['claims']:
        c['rankings']={'bm25':[]}
        if not c['is_checkable'] or not r['chunks']:continue
        values=rankings(c['contextualized_text'],r['chunks'])[method];order=np.argsort(-values,kind='stable')[:10]
        c['rankings']['bm25']=[{**r['chunks'][i],'score':float(values[i]),'rank':n+1,'retriever':method} for n,i in enumerate(order)];c['evidence']=c['rankings']['bm25'][:3]
    r['processing']['extractor']='wp2.1_answer_only_conservative';r['processing']['retriever']=method
    return r
def variant(response,name):
    if name=='original':return copy.deepcopy(response)
    return enhanced(response,'bm25' if name=='extraction' else read(ROOT/'configs/selected_retrieval.json')['method'])
def build_pairs(r):
    out=candidates(r,'bm25',3,True)
    for p in out:p['risk_score']=None
    return out

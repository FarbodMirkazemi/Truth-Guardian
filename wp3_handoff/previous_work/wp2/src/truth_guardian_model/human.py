"""Human annotation integration; blank templates and AI suggestions are never gold."""
import json
from collections import Counter
from sklearn.metrics import cohen_kappa_score,classification_report
VALID={'supported','contradicted','unsupported','mixed','ambiguous','non_checkable'}
def load_annotations(path,require_adjudicated=True):
    result={};pending=0;seen=set()
    for line in open(path,encoding='utf-8'):
        r=json.loads(line);key=r['annotation_id']
        if key in seen:raise ValueError('duplicate annotation ID')
        seen.add(key)
        if r.get('review_status') not in ('pending','completed','adjudicated'):raise ValueError('review status')
        if r.get('review_status')=='pending':
            if r.get('human_verdict') is not None:raise ValueError('pending record has human verdict')
            pending+=1;continue
        if r.get('human_verdict') not in VALID or not r.get('annotator_id'):raise ValueError('invalid human label/provenance')
        if not isinstance(r.get('human_checkable'),bool):raise ValueError('human checkability required')
        for s in r.get('human_source_spans') or []:
            if not 0<=s['start']<s['end']<=len(r['original_answer']):raise ValueError('human span outside answer')
        if require_adjudicated and (r['review_status']!='adjudicated' or not r.get('adjudicator_id')):pending+=1;continue
        result[key]=r
    return result,{'usable_adjudications':len(result),'pending_or_unadjudicated':pending}
def agreement(a,b):
    x,_=load_annotations(a,False);y,_=load_annotations(b,False);ids=sorted(x.keys()&y.keys())
    if not ids:return {'n':0,'agreement':None,'kappa':None}
    if any(x[i]['annotator_id']==y[i]['annotator_id'] for i in ids):raise ValueError('independent reviewer IDs required')
    u=[x[i]['human_verdict'] for i in ids];v=[y[i]['human_verdict'] for i in ids]
    return {'n':len(ids),'agreement':sum(a==b for a,b in zip(u,v))/len(ids),'kappa':float(cohen_kappa_score(u,v)) if len(set(u)|set(v))>1 else None,'disagreements':[i for i in ids if x[i]['human_verdict']!=y[i]['human_verdict']]}

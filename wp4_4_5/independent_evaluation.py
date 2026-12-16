"""Fail-closed prospective evaluation utilities; never used to tune the model."""
import argparse,hashlib,json,sys,urllib.request
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
THRESHOLD=.502388896556772
CONFIG_HASH='d0cc28117e1688c0fb40b75b436c1e8600e94eb5e0829e7451d2b2c4b68c8edb'
def load(path):
    with open(path,encoding='utf-8-sig') as stream:return [json.loads(line) for line in stream if line.strip()]
def locked():
    if hashlib.sha256((ROOT/'wp3_6/final_model_config.json').read_bytes()).hexdigest()!=CONFIG_HASH:raise ValueError('Frozen policy mismatch')
def validate_manifest(m):
    required=['source_disjoint_review_complete','license_review_complete','guidelines_frozen','no_selection_on_evaluation','annotation_blinding_preserved']
    if not all(m.get(k) is True for k in required):raise ValueError('Independent protocol attestations incomplete; human/source review is required')
    if len(set(m.get('reviewer_ids',[])))<2 or not m.get('adjudicator_id') or m['adjudicator_id'] in m['reviewer_ids']:raise ValueError('Two distinct reviewers plus separate adjudicator required')
    if not m.get('guideline_sha256') or not m.get('sampling_seed'):raise ValueError('Prespecified protocol identity required')
def metrics(y,s):
    from sklearn.metrics import precision_recall_fscore_support,accuracy_score,balanced_accuracy_score,matthews_corrcoef,roc_auc_score,average_precision_score
    y=np.asarray(y,dtype=int);s=np.asarray(s,dtype=float);d=(s>=THRESHOLD).astype(int)
    p,r,f,_=precision_recall_fscore_support(y,d,average='binary',zero_division=0)
    out={'n':len(y),'accuracy':float(accuracy_score(y,d)),'balanced_accuracy':float(balanced_accuracy_score(y,d)),'precision':float(p),'recall':float(r),'f1':float(f),'mcc':float(matthews_corrcoef(y,d))}
    if len(set(y))==2:out.update(auroc=float(roc_auc_score(y,s)),average_precision=float(average_precision_score(y,s)))
    return out
def clustered_intervals(rows,n=2000,seed=20261215):
    groups=sorted(set(r['source_id'] for r in rows));rng=np.random.default_rng(seed);values={}
    if len(groups)<2:return {'warning':'Fewer than two source groups; cluster intervals unavailable.'}
    clusters={g:[r for r in rows if r['source_id']==g] for g in groups}
    for _ in range(n):
        sample=[r for g in rng.choice(groups,len(groups),replace=True) for r in clusters[g]]
        for key,value in metrics([r['gold'] for r in sample],[r['score'] for r in sample]).items():
            if key!='n':values.setdefault(key,[]).append(value)
    return {k:{'lower':float(np.quantile(v,.025)),'upper':float(np.quantile(v,.975)),'valid_resamples':len(v)} for k,v in values.items()}
def evaluate(gold,predictions,manifest,bootstrap=2000):
    validate_manifest(manifest)
    if not gold:raise ValueError('No human labels')
    for r in gold:
        if r.get('human_validation_performed') is not True or r.get('annotation_provenance')!='independent_human_adjudicated':raise ValueError('Human validation/signoff missing; automated labels are not independent gold')
        if r.get('guideline_sha256')!=manifest['guideline_sha256'] or r.get('decision') not in [0,1,None]:raise ValueError('Gold schema/guideline mismatch')
    if len({r['sample_id'] for r in gold})!=len(gold):raise ValueError('Duplicate gold sample IDs')
    if len({r['sample_id'] for r in predictions})!=len(predictions):raise ValueError('Duplicate prediction IDs')
    by_id={r['sample_id']:r for r in predictions};rows=[];failures=0
    if set(by_id)-{r['sample_id'] for r in gold}:raise ValueError('Unexpected prediction IDs')
    for g in gold:
        p=by_id.get(g['sample_id'])
        if p is None:failures+=1;continue
        if p.get('source_id')!=g['source_id']:raise ValueError('Source-group join mismatch')
        if p.get('policy_sha256')!=CONFIG_HASH or p.get('threshold')!=THRESHOLD:raise ValueError('Prediction policy mismatch')
        if g['decision'] is None or p.get('score') is None:continue
        if not isinstance(p['score'],(int,float)) or not np.isfinite(p['score']) or not 0<=p['score']<=1:raise ValueError('Invalid prediction score')
        if p.get('decision')!=int(p['score']>=THRESHOLD):raise ValueError('Prediction arithmetic mismatch')
        rows.append({'source_id':g['source_id'],'gold':g['decision'],'score':p['score']})
    return {'human_validation_claim':'Based on supplied human attestations; this tool does not verify identities.','assigned':len(gold),'missing_predictions':failures,'scored_with_resolved_gold':len(rows),'unresolved_gold':sum(r['decision'] is None for r in gold),'conditional_metrics':metrics([r['gold'] for r in rows],[r['score'] for r in rows]) if rows else None,'source_cluster_intervals':clustered_intervals(rows,bootstrap) if rows else {},'threshold':THRESHOLD,'independent_model_tuning':False}
def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='operation',required=True)
    p=sub.add_parser('infer');p.add_argument('--inputs',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p=sub.add_parser('score');p.add_argument('--gold',required=True);p.add_argument('--predictions',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--bootstrap',type=int,default=2000)
    args=parser.parse_args();locked();manifest=json.loads(Path(args.manifest).read_text());validate_manifest(manifest)
    if args.operation=='infer':
        if Path(args.output).exists():raise ValueError('Refusing to overwrite sealed predictions')
        records=load(args.inputs)
        if len({r['source_id'] for r in records})<300 or len(records)<600:raise ValueError('Protocol minimum 300 source groups / 600 responses not met')
        with open(args.output,'x',encoding='utf-8') as stream:
            for r in records:
                body={k:r[k] for k in ['question','response','reference_context']}
                request=urllib.request.Request('http://127.0.0.1:8766/api/v1/analyze',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
                try:
                    with urllib.request.urlopen(request,timeout=135) as response:out=json.load(response)
                    out={k:out.get(k) for k in ['score','decision','status','threshold','policy_sha256','model_version','duration_seconds']}
                except Exception:out={'score':None,'decision':None,'status':'failed','threshold':THRESHOLD,'policy_sha256':CONFIG_HASH}
                stream.write(json.dumps({'sample_id':r['sample_id'],'source_id':r['source_id'],**out})+'\n');stream.flush()
    else:
        if not 100<=args.bootstrap<=10000:raise ValueError('Use 100..10000 cluster resamples')
        gold=load(args.gold)
        if len(gold)<600 or len({r['source_id'] for r in gold})<300:raise ValueError('Protocol minimum 300 groups / 600 responses not met')
        out=evaluate(gold,load(args.predictions),manifest,args.bootstrap)
        Path(args.output).write_text(json.dumps(out,indent=2),encoding='utf-8')
if __name__=='__main__':main()

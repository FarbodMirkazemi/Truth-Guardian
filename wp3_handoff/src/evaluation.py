"""Metrics and explicit-ID alignment only. No fitting, optimization or calibration."""
from handoff_utils import *
import pandas as pd
from truth_guardian_model.evaluation import binary_metrics
def load_features(table):
    if table in ['labels','annotation_records','evaluation_eligibility','explicit_AI_evidence_judgments']:raise ValueError('Labels/eligibility must be loaded explicitly, not as inference features')
    return pd.read_parquet(ROOT/f'artifacts/tables/{table}.parquet')
def load_labels():return pd.read_parquet(ROOT/'artifacts/tables/labels.parquet')
def align(labels,predictions,key):
    if labels[key].duplicated().any() or predictions[key].duplicated().any():raise ValueError('Duplicate join identifiers')
    return labels.merge(predictions,on=key,validate='one_to_one',how='inner')
def evaluate_response(condition,split='test',eligible_ids=None,population=None):
    labels=load_labels();labels=labels[labels.split==split][['sample_id','ground_truth_label']];all_count=len(labels)
    pred=load_features('historical_response_predictions');pred=pred[(pred.model_condition==condition)&(pred.split==split)]
    if split=='train':pred=pred[pred.population==(population or ('source_group_train717' if condition in ['enhanced_base','enhanced_large'] else 'legacy_train480'))]
    if eligible_ids is not None:labels=labels[labels.sample_id.isin(eligible_ids)]
    joined=align(labels,pred[['sample_id','provisional_detection_score','threshold']],'sample_id');joined=joined.dropna(subset=['provisional_detection_score'])
    if joined.empty:return {'status':'no_compatible_predictions','coverage':0,'population':len(labels)}
    thresholds=joined.threshold.unique()
    if len(thresholds)!=1:raise ValueError('Frozen baseline has inconsistent thresholds')
    metrics=binary_metrics(joined.ground_truth_label,joined.provisional_detection_score,float(thresholds[0]));responses=load_features('responses').set_index('sample_id');per={}
    for task in ['QA','Summary','Data2txt']:
        sub=joined[joined.sample_id.map(responses.task_type)==task]
        if not sub.empty:per[task]=binary_metrics(sub.ground_truth_label,sub.provisional_detection_score,float(thresholds[0]))
    return {'metrics':metrics,'per_task':per,'eligible_population':len(labels),'scored':len(joined),'coverage':len(joined)/len(labels),'abstentions_or_missing':len(labels)-len(joined),'total_frozen_split':all_count,'threshold_source':'existing registry baseline; no new threshold selected','independent_test':False}
def evaluate_AI_claims(predictions):
    if not {'annotation_id','hypothesis','non_support_score'}<=set(predictions.columns):raise ValueError('Claim evaluation requires the exact corrected hypothesis,annotation_id and score; IDs alone are unsafe')
    annotations=pd.read_parquet(ROOT/'artifacts/tables/annotation_records.parquet');eligibility=pd.read_parquet(ROOT/'artifacts/tables/evaluation_eligibility.parquet');gold=annotations.merge(eligibility[['annotation_id','strict_AI_heldout_eligible']],on='annotation_id',validate='one_to_one');gold=gold[gold.strict_AI_heldout_eligible & gold.verdict.isin(['supported','contradicted','unsupported'])]
    joined=align(gold,predictions,'annotation_id')
    if (joined.hypothesis!=joined.corrected_claim_text).any():raise ValueError('Prediction hypothesis differs from the corrected annotation target; rerun/match inference explicitly')
    joined=joined.dropna(subset=['non_support_score'])
    return {'provenance':'AI reference judgments; no human validation','eligible_claims':len(gold),'scored':len(joined),'metrics':binary_metrics((joined.verdict!='supported').astype(int),joined.non_support_score,.5) if len(joined) else None,'scope':'provided reference claim diagnostic; unsupported is not contradiction'}
def load_annotation_evidence():
    """Resolve candidate/external IDs in the annotation's own evidence namespace."""
    result=[]
    for r in records(ROOT/'datasets/annotations/exports/annotations.jsonl'):
        for kind,entries in [('candidate',r['candidate_chunks']),('external',r['external_evidence'])]:
            for e in entries:result.append({'parent_annotation_id':r['annotation_id'],'evidence_id':e.get('chunk_id',e.get('id')),'evidence_text':e['text'],'kind':kind,'field_path':e.get('field_path'),'start':e.get('start'),'end':e.get('end'),'original_entry_json':json.dumps(e,ensure_ascii=False)})
    return pd.DataFrame(result)
def evaluate_AI_pairs(predictions):
    from sklearn.metrics import classification_report
    gold=pd.read_parquet(ROOT/'artifacts/tables/explicit_AI_evidence_judgments.parquet');exposed=set(read(ROOT/'previous_work/wp2_1/reports/exposure_group_audit.json')['source_group_exclusions']);gold=gold[(gold.partition!='protocol_pilot')&~gold.parent_annotation_id.isin(exposed)]
    # Pair identity includes the exact corrected hypothesis and ordered evidence group.
    def key(r):return hashlib.sha256(json.dumps([r['annotation_id'],r['premise'],r['hypothesis'],list(r['evidence_ids'])],ensure_ascii=False).encode()).hexdigest()
    gold=gold.copy();predictions=predictions.copy();gold['pair_key']=[key(r) for r in gold.to_dict('records')];predictions['pair_key']=[key(r) for r in predictions.to_dict('records')];joined=align(gold[['pair_key','nli_label']],predictions[['pair_key','predicted_nli_label','inference_status']],'pair_key');joined=joined[joined.inference_status=='ok']
    return {'eligible_explicit_relationships':len(gold),'scored':len(joined),'classification':classification_report(joined.nli_label,joined.predicted_nli_label,labels=['entailment','contradiction','neutral'],output_dict=True,zero_division=0),'provenance':'explicit AI evidence relationships; no automatic unsupported-to-neutral mapping'}

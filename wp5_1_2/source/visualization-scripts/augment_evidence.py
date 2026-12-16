from pathlib import Path
import json,collections,pandas as pd
R=Path.cwd();W=R/'wp5_1_2'
def load(rel):return json.loads((R/rel).read_text(encoding='utf-8-sig'))
x=load('wp5_1_2/evidence/VERIFIED_SCIENTIFIC_DATA.json')
for key,path in {'SNLI acquisition':'wp3_3/reports/external_acquisition.json','WP3.3 silver supervision':'wp3_3/reports/supervision_quality_v2.json','VitaminC diagnostic':'wp3_3/reports/vitaminc_diagnostic.json','RAGBench acquisition':'wp3_4/reports/external_eval_acquisition.json','RAGBench overlap':'wp3_4/reports/external_overlap_audit.json'}.items():x[key]=load(path)
params=load('wp3_4/reports/parameter_counts.json')['models'];names=['final_response','final_token','final_multitask','legacy_nli_base','legacy_nli_large'];by={a['model']:a for a in params};active=[by[n] for n in names];l=load('wp3_4/reports/lettuce_large_parameters.json');active.append({'model':'lettuce_large',**{k:l[k] for k in ['total_parameters','trainable_parameters','mode']},'fitting_trainable_parameters':0,'task':'token','runtime_optimized_parameters':0,'evidence':'Recorded actual Engine .parameters() count'});x['active_neural_parameters']=active;x['active_parameter_sum']=sum(a['total_parameters'] for a in active);assert x['active_parameter_sum']==1463194900;pd.DataFrame(active).to_csv(W/'tables/models/active_neural_parameters.csv',index=False)
runs=[]
for p in sorted((R/'wp3_4/models/trained').glob('*/complete.json')):
 c=load(p.parent.relative_to(R)/'config.json');done=load(p.relative_to(R));runs.append({'run':p.parent.name,**{k:c.get(k) for k in ['base','mode','task','lr','token_weight','total_parameters','trainable_parameters','rank','steps_target','seed','max_tokens']},'actual_steps':done['steps_completed'],'train_rows':done['train_rows'],'best_recorded_dev_f1':done['best_response_validation_f1']})
x['all_training_runs']=runs;pd.DataFrame(runs).to_csv(W/'tables/models/all_recorded_training_runs.csv',index=False)
cols=load('wp3_4/configs/policies.v1.json')['clean_hybrid']['feature_columns'];groups=['specialized']*24+['NLI_response_evidence']*329+['typed_diagnostics']*7;assert len(cols)==360
pd.DataFrame({'index':range(360),'feature':cols,'group':groups}).to_csv(W/'tables/models/complete_hybrid_feature_dictionary.csv',index=False);x['feature_groups']={'specialized':24,'NLI_response_evidence':329,'typed_diagnostics':7}
# Frozen numeric segmentation statistics, no corpus text duplication.
e=[]
for split in ['train','val','test']:
 d=pd.read_parquet(R/f'wp3_2/artifacts/{split}_features.parquet',columns=['sample_id','claim_count','chunk_count','checkable_claim_count']);d['split']=split;e.append(d)
pd.concat(e).to_csv(W/'source/chart-data/enhanced_claim_chunk_distributions.csv',index=False)
(W/'evidence/VERIFIED_SCIENTIFIC_DATA.json').write_text(json.dumps(x,indent=2,default=str),encoding='utf8')
pd.read_csv(W/'tables/experiments/all_historical_comparisons.csv').to_csv(W/'evidence/EXPERIMENTAL_RESULTS_INDEX.csv',index=False)
print('Regeneration metadata augmented; active count',x['active_parameter_sum'],'runs',len(runs))

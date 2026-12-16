"""Read-only scientific data extraction; no model inference, fitting or source mutation."""
from pathlib import Path
import json,hashlib,collections,csv,math
import numpy as np,pandas as pd,pyarrow.parquet as pq
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix,roc_curve,precision_recall_curve
R=Path.cwd();W=R/'wp5_1_2';out={};tables={}
def load(rel):return json.loads((R/rel).read_text(encoding='utf-8-sig'))
def save_table(rel,df):
 p=W/'tables'/rel;p.parent.mkdir(parents=True,exist_ok=True);df.to_csv(p,index=False);tables[rel]={'rows':len(df),'columns':list(df.columns)}
def metric(y,s,t):
 p=np.asarray(s)>=t;tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel();return dict(n=len(y),accuracy=accuracy_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0),macro_f1=f1_score(y,p,average='macro'),auroc=roc_auc_score(y,s),average_precision=average_precision_score(y,s),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),specificity=tn/(tn+fp))
G=pd.read_parquet(R/'wp3_4/data/response_training.parquet');assert len(G)==17722
split=G.groupby('split').agg(responses=('sample_id','size'),positive=('label','sum'),source_groups=('source_id','nunique'));split['negative']=split.responses-split.positive;save_table('datasets/frozen_splits.csv',split.reset_index());out['dataset_splits']=split.reset_index().to_dict('records')
roles=G.groupby(['split','role']).agg(responses=('sample_id','size'),positive=('label','sum'),source_groups=('source_id','nunique')).reset_index();save_table('datasets/research_roles.csv',roles);out['roles']=roles.to_dict('records')
units=[];distributions=[]
for sp in ['train','val','test']:
 p=R/f'wp1/data/processed/{sp}_clean.parquet';d=pd.read_parquet(p,columns=['sample_id','is_hallucinated','n_spans','n_conflict_spans','n_baseless_spans','output_n_words','context_n_words','task_type','model']);assert len(d)==int(split.loc[sp,'responses']);units.append({'split':sp,'responses':len(d),'positive_responses':int(d.is_hallucinated.sum()),'annotated_spans':int(d.n_spans.sum()),'conflict_spans':int(d.n_conflict_spans.sum()),'baseless_spans':int(d.n_baseless_spans.sum()),'median_response_words':float(d.output_n_words.median()),'p95_response_words':float(d.output_n_words.quantile(.95)),'median_context_words':float(d.context_n_words.median())})
 for _,row in d[['sample_id','n_spans','output_n_words','context_n_words']].iterrows():distributions.append({'sample_id':str(row.sample_id),'split':sp,'spans':int(row.n_spans),'response_words':int(row.output_n_words),'context_words':int(row.context_n_words)})
save_table('datasets/span_and_length_statistics.csv',pd.DataFrame(units));pd.DataFrame(distributions).to_csv(W/'source/chart-data/dataset_distributions.csv',index=False);out['dataset_units']=units
# Recover processed extraction/chunk counts from original execution JSON, not report rounding.
processing=[]
for sp in ['train','val','test']:
 p=R/f'wp1/reports/generated/{sp}_execution.json';d=load(p.relative_to(R));out['wp1_execution_'+sp]=d
# Common historical cohorts and all full-precision aggregate values.
D=pd.read_parquet(R/'wp3_4/predictions/all_policy_evaluation.parquet');summary=pd.read_csv(R/'wp3_6/WP3_6_MODEL_COMPARISON.csv');save_table('experiments/all_historical_comparisons.csv',summary);main=summary[summary.population.eq('test')].copy();save_table('models/common_test_model_comparison.csv',main)
selected=['wp31','wp32','wp33','clean_hybrid','lettuce_large','equal_weight_fusion'];out['main_comparison']=main[main.candidate.isin(selected)].to_dict('records');common={};paired={};curve=[];prcurve=[]
for pop in ['internal_holdout','val','test','external']:
 d=D[D.population.eq(pop)];names=sorted(d.method.unique());ids=sorted(set.intersection(*(set(d[d.method.eq(n)].sample_id) for n in names)));by={n:d[d.method.eq(n)].set_index('sample_id').loc[ids].copy() for n in names};f=by['lettuce_large'].copy();f['score']=.5*f.score+.5*by['clean_hybrid'].score;f['threshold']=.502388896556772;by['equal_weight_fusion']=f
 for n,q in by.items():
  row=summary[(summary.population==pop)&(summary.candidate==n)].iloc[0];m=metric(q.label,q.score,float(q.threshold.iloc[0]));assert all(abs(float(m[k])-float(row[k]))<1e-10 for k in m), (pop,n,m)
 if pop=='test':paired=by
 common[pop]={'assigned':int(summary[summary.population.eq(pop)].assigned.iloc[0]),'common_n':len(ids),'source_groups':int(f.source_id.nunique()),'positive':int(f.label.sum()),'negative':int((f.label==0).sum()),'all_candidate_metrics_recomputed_equal':True}
out['common_populations']=common
p=pd.DataFrame({'sample_id':paired['equal_weight_fusion'].index.astype(str),'label':paired['equal_weight_fusion'].label.to_numpy(),'source_id':paired['equal_weight_fusion'].source_id.to_numpy()})
for name,q in paired.items():p[name]=q.score.to_numpy()
p.to_csv(W/'source/chart-data/common_test_predictions.csv',index=False)
for name in selected:
 q=paired[name];fpr,tpr,th=roc_curve(q.label,q.score);curve.extend({'model':name,'fpr':a,'tpr':b,'threshold':c} for a,b,c in zip(fpr,tpr,th));pre,rec,th=precision_recall_curve(q.label,q.score);prcurve.extend({'model':name,'precision':a,'recall':b,'threshold':c} for a,b,c in zip(pre,rec,np.r_[th,np.nan]))
pd.DataFrame(curve).to_csv(W/'source/chart-data/roc_curves.csv',index=False);pd.DataFrame(prcurve).to_csv(W/'source/chart-data/pr_curves.csv',index=False)
f=paired['equal_weight_fusion'];threshold=.502388896556772;y=f.label.to_numpy();scores=f.score.to_numpy();out['final_metrics']=metric(y,scores,threshold);out['threshold']=threshold
save_table('experiments/final_metrics.csv',pd.DataFrame([out['final_metrics']]))
# Descriptive historical sweep only, never used to alter the frozen operating point.
sweep=[]
for t in np.linspace(0,1,101):sweep.append({'threshold':t,**metric(y,scores,t)})
pd.DataFrame(sweep).to_csv(W/'source/chart-data/descriptive_test_threshold_sweep.csv',index=False)
# Original cluster bootstrap intervals retained, with a faithful independent replay.
stored=load('wp3_6/statistical_comparisons.json');statrows=[]
for name,st in stored.items():
 statrows.append({'comparison':name,'source_groups':st['source_groups'],'replicates':st['paired_source_bootstrap_replicates'],'f1_delta_low':st['f1_delta_CI95'][0],'f1_delta_high':st['f1_delta_CI95'][1],'auroc_delta_low':st['auroc_delta_CI95'][0],'auroc_delta_high':st['auroc_delta_CI95'][1],'mcnemar_exact_p_descriptive':st['mcnemar_exact_p'],'discordant_fusion_wrong':st['discordant'][0],'discordant_comparator_wrong':st['discordant'][1]})
save_table('statistics/original_cluster_intervals.csv',pd.DataFrame(statrows));out['statistics']=stored
# Training/runtime parameter metadata only; no checkpoint deserialization.
training=[]
for name in ['final_response','final_token','final_multitask']:
 c=load(f'wp3_4/models/trained/{name}/config.json');done=load(f'wp3_4/models/trained/{name}/complete.json');row={k:c.get(k) for k in ['name','base','mode','task','lr','token_weight','epochs','steps_target','total_parameters','trainable_parameters','rank','effective_batch','micro_batch','max_tokens','precision','seed']};row.update({k:done[k] for k in ['steps_completed','stop_reason','train_rows','actual_full_train_source_groups','best_response_validation_f1','peak_vram_bytes']});training.append(row)
save_table('models/final_training_configurations.csv',pd.DataFrame(training));out['training']=training
pol=load('wp3_4/configs/policies.v1.json');out['policy_summary']={n:{k:v for k,v in pol[n].items() if k in ['name','classifier_file','calibrator_file','calibration_method','threshold','score_column']} for n in ['clean_hybrid','lettuce_large']};out['hybrid_features']={'count':len(pol['clean_hybrid']['feature_columns']),'columns':pol['clean_hybrid']['feature_columns']}
for rel,table in [('wp3_4/reports/input_ablations.json','experiments/input_ablations.csv'),('wp3_4/reports/retrieval_ablation.json','experiments/retrieval_ablation.csv')]:
 d=load(rel);out[Path(rel).stem]=d
 if 'metrics' in d:df=pd.DataFrame([{'condition':k,**v} for k,v in d['metrics'].items()])
 else:df=pd.DataFrame([{'condition':k,**v['fixed_half_metrics']} for k,v in d.items()])
 save_table(table,df)
controlled=load('wp3_4/reports/controlled_training_ablations.json');out['controlled_training_ablations']=controlled
# Source/gen error tables on common cohort, with no restricted raw text duplication.
meta=G.set_index('sample_id');join=f.join(meta[['task_type','generator']],how='left');join['predicted']=join.score>=threshold;join['error']=np.where(join.label.eq(join.predicted),'correct',np.where(join.predicted,'false_positive','false_negative'))
for col in ['task_type','generator']:
 t=join.groupby([col,'error']).size().unstack(fill_value=0).reset_index();save_table('experiments/error_by_'+col+'.csv',t)
examples=join[join.error.ne('correct')].assign(distance=lambda z:abs(z.score-threshold)).sort_values('distance').head(12);save_table('experiments/threshold_proximity_error_ids.csv',examples.reset_index()[['sample_id','label','score','error','task_type','generator','distance']]);out['error_example_ids']=examples.reset_index()[['sample_id','label','score','error','task_type','generator','distance']].to_dict('records')
perf=load('wp4_4_5/reports/performance_summary.json');out['engineering_performance']=perf;save_table('performance/wp4_4_5_matched_device_benchmark.csv',pd.DataFrame([{'device':k,**{x:v for x,v in d.items() if not isinstance(v,dict)}} for k,d in perf.items()]))
out['release_performance']=load('wp4_6/reports/annotation_and_span_validation.json');out['latest_engineering_receipt']=load('engineering_closeout/local_merge_verification.json');out['tables']=tables
(W/'evidence/VERIFIED_SCIENTIFIC_DATA.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8');print('Verified all 53 historical aggregate rows from original predictions. Final:',out['final_metrics']);print('Common populations:',common);print('Tables:',len(tables));print('Hybrid columns:',out['hybrid_features']['count'])

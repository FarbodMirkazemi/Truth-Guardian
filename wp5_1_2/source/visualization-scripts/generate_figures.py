from pathlib import Path
import sys,json,csv,subprocess,shutil,textwrap
R=Path.cwd(); W=R/'wp5_1_2';sys.path.insert(0,str(W/'internal/build-deps'))
import pandas as pd,numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageOps,ImageDraw
P='#8053b1'; L='#c297ea'; G='#258b89'; O='#b96b20'; BG='#f7f4fb'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#322640','svg.fonttype':'none','pdf.fonttype':42,'savefig.dpi':300})
idx=[]
for folder in ['presentation-assets/figures','presentation-assets/screenshots','source/diagram-sources','source/report-build']:(W/folder).mkdir(parents=True,exist_ok=True)
def register(id,title,cat,caption,sources,stem):
 d={'id':id,'title':title,'category':cat,'caption':caption,'sources':sources,'png':str(stem.with_suffix('.png').relative_to(W)).replace('\\','/'),'pdf':str(stem.with_suffix('.pdf').relative_to(W)).replace('\\','/'),'svg':str(stem.with_suffix('.svg').relative_to(W)).replace('\\','/'),'editable_source':str(stem.with_suffix('.dot').relative_to(W)).replace('\\','/') if id.startswith('F') else 'source/visualization-scripts/generate_figures.py'};idx.append(d)
 stem.with_suffix('.metadata.json').write_text(json.dumps(d,indent=2))
def chart(id,title,cat,caption,sources,fig):
 fig.suptitle(title,fontsize=14,color=P);fig.tight_layout(rect=(0,0,1,.95));stem=W/'figures'/cat/(id+'_'+title.lower().replace(' ','_').replace('/','-'))
 for ext in ['png','pdf','svg']:fig.savefig(stem.with_suffix('.'+ext),bbox_inches='tight',facecolor='white')
 plt.close(fig);register(id,title,cat,caption,sources,stem)
def diagram(id,title,cat,nodes,edges,source):
 stem=W/'figures'/cat/(id+'_'+title.lower().replace(' ','_'))
 def dot(dark=False):
  bg='#171124' if dark else 'white';fg='#f3ebff' if dark else '#30213f';fill='#322044' if dark else '#f0e9fa';border='#c59af0' if dark else P
  s=['digraph G {','graph [rankdir=TB,bgcolor="'+bg+'",pad=.28,nodesep=.32,ranksep=.42];','node [shape=box,style="rounded,filled",fontname="Arial",fontsize=15,margin=".18,.13",fillcolor="'+fill+'",fontcolor="'+fg+'",color="'+border+'"];','edge [color="'+border+'",arrowsize=.7,penwidth=1.5];']
  for i,t in enumerate(nodes):s.append('n%d [label=%s];'%(i,json.dumps(t,ensure_ascii=False)))
  s += ['n%d -> n%d;'%(a,b) for a,b in edges];return '\n'.join(s+['}'])
 stem.with_suffix('.dot').write_text(dot(),encoding='utf8')
 for ext in ['svg','pdf','png']:subprocess.run([shutil.which('dot') or 'dot','-T'+ext,'-Gdpi=300',str(stem.with_suffix('.dot')),'-o',str(stem.with_suffix('.'+ext))],check=True)
 register(id,title,cat,title+'. Arrows denote implemented processing or artifact dependencies, not causal experimental effects.',source,stem)
 if id in ['F01','F02','F09','F11','F14','F15']:
  ds=W/'presentation-assets/figures'/(id+'_dark');ds.with_suffix('.dot').write_text(dot(True),encoding='utf8')
  for ext in ['svg','png','pdf']:subprocess.run([shutil.which('dot') or 'dot','-T'+ext,'-Gdpi=300',str(ds.with_suffix('.dot')),'-o',str(ds.with_suffix('.'+ext))],check=True)
S=[
('F01','Research overview','methodology',['Frozen data and provenance','Claim and evidence analysis','NLI and specialized encoders','Controlled historical comparison','Frozen fusion and local application','Scientific limitations and handoff'],[(0,1),(1,2),(2,3),(3,4),(4,5)],'wp3_6/WP3_6_MODEL_COMPARISON.csv'),
('F02','Overall architecture','architecture',['Question + answer + references','Validation and evidence windows','Lettuce Large token detector','Clean Hybrid feature pipeline','Equal-weight score fusion','Decision + claim explanations + spans'],[(0,1),(1,2),(1,3),(2,4),(3,4),(4,5)],'wp3_6/comprehensive_evaluation.py'),
('F03','Dataset structure','datasets',['RAGTruth: 17,790 original responses','68 exact duplicates removed','17,722 frozen responses','Train 13,525','Validation 1,504','Test 2,693'],[(0,1),(1,2),(2,3),(2,4),(2,5)],'wp3_4/data/response_training.parquet'),
('F04','Data engineering units','datasets',['17,722 responses','WP1 extraction','158,108 evidence chunks','143,438 candidate claims','132,655 checkable claims','WP3.4: response and answer-span supervision'],[(0,1),(1,2),(1,3),(3,4),(0,5)],'wp1/reports/generated/test_execution.json'),
('F05','Claim extraction','methodology',['Original answer and offsets','Sentence and clause candidates','Atomicity and checkability analysis','Retain candidate text and source span','Evidence-relative claim explanations'],[(0,1),(1,2),(2,3),(3,4)],'wp3_handoff/previous_work/wp2_1/src/extraction.py'),
('F06','Evidence selection','methodology',['Supplied reference text','Deterministic overlapping chunks','BM25 lexical ranking','Top evidence candidates and ranks','Premise–claim NLI pairs'],[(0,1),(1,2),(2,3),(3,4)],'wp3_2/artifacts/test_features.parquet'),
('F07','Natural language inference','models',['Evidence premise + claim hypothesis','DeBERTa base NLI','DeBERTa large NLI','Explicit entailment / contradiction / neutral map','Equal-weight NLI features'],[(0,1),(0,2),(1,3),(2,3),(3,4)],'wp3_4/src/truth_guardian_wp34/model.py'),
('F08','WP3.1 baseline','models',['Extract checkable claims','Rank supplied evidence','Weighted three-class NLI','Risk: max(1 − best entailment, contradiction)','Maximum assessable claim risk'],[(0,1),(1,2),(2,3),(3,4)],'wp3_1'),
('F09','Clean Hybrid','models',['Three trained ModernBERT detectors','Original NLI and evidence features','24 specialized features','329 NLI / response / evidence features','7 typed diagnostics','Concatenate 360 features','Frozen histogram gradient boosting'],[(0,2),(1,3),(2,5),(3,5),(4,5),(5,6)],'wp3_4/reports/parameter_inventory_complete.json'),
('F10','Lettuce Large','models',['Paired question + reference and answer','Pinned external Large checkpoint','ModernBERT: 28 layers, hidden 1,024','Answer-token positive scores','Offset aggregation and maximum risk'],[(0,1),(1,2),(2,3),(3,4)],'wp3_4/reports/lettuce_large_parameters.json'),
('F11','Final score fusion','architecture',['Lettuce Large score','Clean Hybrid score','Clip each to [10⁻⁷, 1 − 10⁻⁷]','s = 0.5 sL + 0.5 sH','Hallucination if s ≥ 0.502388896556772','Uncalibrated score; abstain if unscorable'],[(0,2),(1,2),(2,3),(3,4),(4,5)],'wp3_6/comprehensive_evaluation.py'),
('F12','Inference windows','architecture',['Validate question, answer and evidence','Tokenize paired input and offsets','Reference and answer windows; maximum 32','CPU FP32 or CUDA mixed precision','Maximum scores across overlapping offsets','Aggregate response score and span slices'],[(0,1),(1,2),(2,3),(3,4),(4,5)],'wp3_4/src/truth_guardian_wp34'),
('F13','Distinct output units','architecture',['One response and supplied evidence','Claim objects and NLI explanation','Token offsets and localized spans','Response-level fusion decision','Keep these units separate in evaluation'],[(0,1),(0,2),(0,3),(1,4),(2,4),(3,4)],'wp4_1'),
('F14','Frontend and backend','system',['Next.js / React workspace','Loopback HTTP API :8766','FastAPI validation and job queue','One inference worker; two waiting jobs','Frozen model service','Structured result and evidence display'],[(0,1),(1,2),(2,3),(3,4),(4,5),(5,0)],'wp4_6'),
('F15','Local runtime deployment','system',['Verified application ZIP + manifest','External pinned model artifacts','Python 3.12.9 runtime','FastAPI + frozen fusion','Next.js local frontend :3000','CPU or RTX 4050 Laptop CUDA'],[(0,2),(1,3),(2,3),(3,4),(3,5)],'wp4_6/SHA256SUMS.txt'),
('F16','Request sequence','system',['Browser sends analysis through Next.js proxy','FastAPI validates and queues work','HTTP handler awaits internal future','Worker computes scores and explanations','Future delivers result; request returns JSON','Browser renders result; disconnect suppresses delivery'],[(0,1),(1,2),(2,3),(3,4),(4,5)],'wp4_1/src/truth_guardian_service/app.py; Truth-Guardian-Frontend/lib/proxy.mjs')]
overrides={
'F04':(['17,790 original RAGTruth responses','Exact context / answer deduplication\n68 duplicates removed','17,722 frozen responses\nSchema, labels and source mappings','WP1 claim and evidence processing','158,108 evidence chunks','143,438 candidate claims','132,655 checkable claims','WP3.4 answer-span reconstruction\n56 excluded from span supervision only'],[(0,1),(1,2),(2,3),(3,4),(3,5),(5,6),(2,7)]),
'F09':(['Question + references + answer','Three ModernBERT-base detectors\nResponse: partial last 4 layers\nCLS + mean + max -> response head\nToken: full encoder + token head\nMultitask: rank-8 attention LoRA\nResponse and token heads','8 summaries per detector\n3 x 8 = 24 features','Original NLI / response\nand evidence pipeline\n329 features','Typed comparisons\n7 diagnostic features','Concatenate 360 features','Histogram gradient boosting\n100 iterations, max 7 leaves, L2=10','Clean Hybrid component score'],[(0,1),(0,3),(0,4),(1,2),(2,5),(3,5),(4,5),(5,6),(6,7)]),
'F02':(['User: question + answer + references','Next.js / React frontend','FastAPI validation and inference worker','Evidence preparation and paired windows','Lettuce Large token detector','Clean Hybrid feature pipeline','50% / 50% score fusion','Structured result: verdict, claims, evidence, spans','Frontend displays evidence-relative analysis'],[(0,1),(1,2),(2,3),(3,4),(3,5),(4,6),(5,6),(6,7),(7,8)]),
'F03':(['RAGTruth source record','Question and supplied reference','Generated response and response label','Candidate claims + original answer offsets','Selected evidence chunks and identifiers','Gold hallucination spans + label types','Separate response / claim / token units'],[(0,1),(0,2),(2,3),(1,4),(2,5),(3,6),(4,6),(5,6)]),
'F11':(['Validated question + answer + references','Paired input and reference windows','Lettuce Large branch','Clean Hybrid branch: 360 features','Clip each raw score to [1e-7, 1 - 1e-7]','s = 0.5 sL + 0.5 sH','Hallucination if s >= 0.502388896556772','Otherwise non-hallucination; unscorable -> abstain'],[(0,1),(1,2),(1,3),(2,4),(3,4),(4,5),(5,6),(6,7)])}
srcmap={'F07':'wp3_handoff/previous_work/wp2_1/src/model.py','F08':'wp3_1/src/truth_guardian_wp3/scoring.py','F09':'wp3_4/configs/policies.v1.json; wp3_4/src/truth_guardian_wp34/model.py'}
S=[(id,title,cat,*overrides[id],srcmap.get(id,src)) if id in overrides else (id,title,cat,nodes,edges,srcmap.get(id,src)) for id,title,cat,nodes,edges,src in S]
wanted=sys.argv[sys.argv.index('--diagrams-only')+1].split(',') if '--diagrams-only' in sys.argv else None
for spec in S:
 if wanted is None or spec[0] in wanted:diagram(*spec)
if wanted is not None:
 old=json.loads((W/'visualization-catalog/FIGURE_INDEX.json').read_text());updates={a['id']:a for a in idx};old=[updates.get(a['id'],a) for a in old]
 (W/'visualization-catalog/FIGURE_INDEX.json').write_text(json.dumps(old,indent=2));pd.DataFrame(old).to_csv(W/'visualization-catalog/FIGURE_INDEX.csv',index=False)
 (W/'source/diagram-sources/DIAGRAM_SPECIFICATIONS.json').write_text(json.dumps(S,indent=2));sys.exit(0)
read=lambda p:pd.read_csv(W/p)
d=read('tables/datasets/frozen_splits.csv');m=read('tables/models/common_test_model_comparison.csv').set_index('candidate');pred=read('source/chart-data/common_test_predictions.csv')
models=['wp31','wp32','wp33','clean_hybrid','lettuce_large','equal_weight_fusion'];names=['WP3.1','WP3.2','WP3.3','Clean Hybrid','Lettuce Large','Final fusion'];colors=['#c2b5d6','#a68cbe','#8963ad',G,O,P]
fig,ax=plt.subplots(figsize=(7,4)); ax.bar(d['split'],d.negative,color=L,label='Non-hallucination');ax.bar(d['split'],d.positive,bottom=d.negative,color=P,label='Hallucination');ax.set_ylabel('Responses');ax.legend();chart('C01','Frozen response splits','datasets','Response counts after 68 exact duplicate removals. Original labels, not project human validation.','wp3_4/data/response_training.parquet',fig)
fig,ax=plt.subplots(figsize=(6,4));ax.bar(['Non-hallucination','Hallucination'],[10058,7664],color=[L,P]);ax.set_ylabel('Responses');chart('C02','Class distribution','datasets','All 17,722 frozen responses; positive means hallucination.','wp3_4/data/response_training.parquet',fig)
z=read('source/chart-data/dataset_distributions.csv');print('distribution fields',list(z.columns),flush=True)
for id,col,title in [('C03','answer_words','Response length'),('C05','gold_span_count','Gold span counts')]:
 if col not in z:col=next(c for c in z if ('word' in c if id=='C03' else 'span' in c))
 fig,ax=plt.subplots(figsize=(7,4));ax.hist(z[col],bins=35,color=P);ax.set_xlabel(col.replace('_',' '));ax.set_ylabel('Responses');ax.set_yscale('log');chart(id,title,'datasets','Descriptive frozen-corpus distribution; logarithmic response-count axis.','wp3_4/data/response_training.parquet',fig)
e=read('source/chart-data/enhanced_claim_chunk_distributions.csv');fig,axs=plt.subplots(1,2,figsize=(9,4))
for ax,col in zip(axs,['claim_count','chunk_count']):ax.hist(e[col],bins=30,color=P);ax.set_xlabel(col.replace('_',' '));ax.set_ylabel('Responses');ax.set_yscale('log')
chart('C04','Enhanced extraction units','datasets','WP3.2 segmentation units; these differ from original WP1 extraction counts.','wp3_2/artifacts/test_features.parquet',fig)
fig,ax=plt.subplots(figsize=(6,4));ax.bar(['Conflict','Baseless'],[5525,8764],color=[G,P]);ax.set_ylabel('Annotated spans');chart('C06','Original gold span categories','datasets','14,289 original dataset spans; counts are not response labels.','wp1/data/processed/test_clean.parquet',fig)
fig,axs=plt.subplots(2,4,figsize=(12,7))
for ax,metric in zip(axs.flat,['accuracy','balanced_accuracy','precision','recall','f1','macro_f1','auroc','average_precision']):ax.bar(range(6),m.loc[models,metric],color=colors);ax.set_title(metric.replace('_',' '));ax.set_ylim(0,1);ax.set_xticks(range(6),names,rotation=70,fontsize=8)
chart('C07','Common historical Test metrics','results','Shared scored cohort n=2,672 of 2,693 assigned; own frozen thresholds; historical exposure applies.','wp3_6/WP3_6_MODEL_COMPARISON.csv',fig)
fig,ax=plt.subplots(figsize=(8,4));v=m.loc[models,'f1'];ax.barh(names,v,color=colors);ax.set_xlim(0,1);ax.set_xlabel('Hallucination-class F1');ax.invert_yaxis()
for i,t in enumerate(v):ax.text(t+.008,i,f'{t:.4f}',va='center')
chart('C08','Historical Test F1 comparison','results','Same 2,672 responses. Final fusion is not an independent unbiased test estimate.','wp3_6/WP3_6_MODEL_COMPARISON.csv',fig)
fig,ax=plt.subplots(figsize=(7,5))
for k,n,c in zip(models,names,colors):ax.scatter(m.loc[k,'recall'],m.loc[k,'precision'],color=c,label=n,s=75)
ax.set(xlabel='Recall',ylabel='Precision',xlim=(.5,1),ylim=(.4,1));ax.legend();chart('C09','Frozen operating points','results','Positive class is hallucination; thresholds differ across model families.','wp3_6/WP3_6_MODEL_COMPARISON.csv',fig)
for id,file,x,y,title in [('C10','roc_curves.csv','fpr','tpr','ROC curves'),('C11','pr_curves.csv','recall','precision','Precision recall curves')]:
 data=read('source/chart-data/'+file);fig,ax=plt.subplots(figsize=(7,5))
 for k,n,c,ls in zip(models,names,colors,['-', '--', ':', '-.', (0,(5,1,1,1)), (0,(7,2))]):a=data[data.model==k];ax.plot(a[x],a[y],label=n,color=c,linestyle=ls)
 if id=='C10':ax.plot([0,1],[0,1],':',color='gray')
 else:ax.axhline(943/2672,ls=':',color='gray',label='Prevalence')
 ax.set(xlabel=x.replace('_',' '),ylabel=y.replace('_',' '),xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8);chart(id,title,'results','Saved scores on common Test n=2,672; AUROC and average precision are distinct summaries.','wp3_4/predictions/all_policy_evaluation.parquet',fig)
def cm(ax,k):
 a=m.loc[k];mat=np.array([[a.tn,a.fp],[a.fn,a.tp]],int);ax.imshow(mat,cmap='Purples');ax.set_xticks([0,1],['Predicted −','Predicted +']);ax.set_yticks([0,1],['Actual −','Actual +'])
 for (i,j),v in np.ndenumerate(mat):ax.text(j,i,str(v),ha='center',va='center',color='white' if v>mat.max()/2 else P)
fig,axs=plt.subplots(2,3,figsize=(10,6))
for ax,k,n in zip(axs.flat,models,names):cm(ax,k);ax.set_title(n)
chart('C12','Confusion matrices','results','Rows actual; columns predicted; positive hallucination; shared historical Test cohort.','wp3_6/WP3_6_MODEL_COMPARISON.csv',fig)
fig,ax=plt.subplots(figsize=(6,5));cm(ax,'equal_weight_fusion');chart('C13','Final fusion confusion matrix','results','TN=1,521, FP=208, FN=176, TP=767; n=2,672.','wp3_6/WP3_6_MODEL_COMPARISON.csv',fig)
fig,ax=plt.subplots(figsize=(8,4))
for lab,col,n in [(0,L,'Non-hallucination'),(1,P,'Hallucination')]:ax.hist(pred.loc[pred.label==lab,'equal_weight_fusion'],bins=30,alpha=.65,color=col,label=n)
ax.axvline(.502388896556772,color=G,ls='--',label='Frozen threshold');ax.set(xlabel='Uncalibrated fusion score',ylabel='Responses');ax.legend();chart('C14','Fusion score distribution','results','Score overlap makes some false positives and false negatives unavoidable at this operating point.','wp3_4/predictions/all_policy_evaluation.parquet',fig)
sw=read('source/chart-data/descriptive_test_threshold_sweep.csv');fig,ax=plt.subplots(figsize=(8,4))
for metric,col in [('precision',G),('recall',O),('f1',P)]:ax.plot(sw.threshold,sw[metric],label=metric,color=col)
ax.axvline(.502388896556772,color='gray',ls='--');ax.set(xlabel='Threshold (retrospective only)',ylabel='Metric',ylim=(0,1));ax.legend();chart('C15','Descriptive threshold sensitivity','results','Retrospective Test plot, never used to choose or alter the frozen threshold.','wp3_4/predictions/all_policy_evaluation.parquet',fig)
fig,ax=plt.subplots(figsize=(7,5))
for lab,col,n in [(0,L,'Non-hallucination'),(1,P,'Hallucination')]:a=pred[pred.label==lab];ax.scatter(a.clean_hybrid,a.lettuce_large,s=6,alpha=.3,color=col,label=n)
ax.set(xlabel='Clean Hybrid score',ylabel='Lettuce Large score');ax.legend();chart('C16','Component complementarity','results','Each point is a response. Scatter is descriptive, not evidence of independent component errors.','wp3_4/predictions/all_policy_evaluation.parquet',fig)
a=read('tables/experiments/input_ablations.csv');fig,ax=plt.subplots(figsize=(9,6));labels=[s.replace('final_','').replace('reference_withheld_diagnostic','reference withheld').replace('_',' ') for s in a.condition];ax.barh(labels,a.f1,color=P);ax.set_xlim(0,1);ax.set_xlabel('F1 at fixed 0.5');ax.invert_yaxis();chart('C17','Input withholding diagnostic','ablations','Same 60 pilot_dev responses; altered inputs are not a missing-evidence runtime test.','wp3_4/reports/input_ablations.json',fig)
keys=['clean_hybrid','no_nli','nli_only','no_numeric'];fig,ax=plt.subplots(figsize=(7,4));ax.bar(keys,m.loc[keys,'f1'],color=[P,L,G,O]);ax.set(ylim=(0,1),ylabel='F1');chart('C18','Refitted family comparisons','ablations','Families were refitted and thresholded; these are not causal single-feature removal estimates.','wp3_6/WP3_6_MODEL_COMPARISON.csv',fig)
a=read('tables/experiments/recorded_fusion_alternatives.csv');a=a[a.population=='historical_test'];print('blend fields',list(a),flush=True)
fig,ax=plt.subplots(figsize=(6,4));ax.bar(['25% Lettuce','50% Lettuce','75% Lettuce'],a.f1,color=[L,P,G]);ax.set(ylabel='F1',ylim=(0,1));chart('C19','Recorded blend alternatives','ablations','Each blend uses its own recorded frozen threshold; historical cohort n=2,672.','wp3_5/model_comparison.csv',fig)
a=read('tables/statistics/original_cluster_intervals.csv');fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,metric in zip(axs,['f1','auroc']):
 for i,row in a.iterrows():lo=row[metric+'_delta_low'];hi=row[metric+'_delta_high'];ax.plot([lo,hi],[i,i],color=P,lw=3);ax.scatter([m.loc["equal_weight_fusion",metric]-m.loc[row["comparison"],metric]],[i],color=P,s=18)
 ax.axvline(0,color='gray',ls=':');ax.set_yticks(range(len(a)),a.comparison);ax.set_xlabel('Fusion − comparator: '+metric);ax.invert_yaxis()
chart('C20','Paired source bootstrap intervals','statistics','95% pointwise percentile intervals; 2,000 replicates, 450 source groups; dots are paired point estimates.','wp3_6/comprehensive_evaluation.py',fig)
a=read('tables/performance/wp4_4_5_matched_device_benchmark.csv');fig,axs=plt.subplots(2,2,figsize=(9,6))
for ax,col,title in zip(axs.flat,['startup_seconds','warm_median_seconds','medium_evidence_seconds','long_evidence_seconds'],['Startup','Warm short (median of 6)','Medium evidence','Long evidence']):ax.bar(a.device,a[col],color=[L,P]);ax.set_ylabel('Seconds');ax.set_title(title)
chart('C21','Matched local latency measurements','performance','WP4.4–4.5 single-host campaign. Startup, warm requests and length fixtures are distinct measurements.','wp4_4_5',fig)
fig,axs=plt.subplots(1,2,figsize=(8,4));axs[0].bar(a.device,a.backend_peak_process_rss_bytes/1e9,color=[L,P]);axs[0].set_ylabel('Peak backend RSS (GB decimal)');axs[1].bar(['Allocated','Reserved'],[2571540480/1e9,2738880512/1e9],color=[G,P]);axs[1].set_ylabel('CUDA VRAM (GB decimal)');chart('C22','Recorded runtime memory','performance','RSS and CUDA allocation are different measures; not logical parameter counts.','wp4_4_5',fig)
fig,ax=plt.subplots(figsize=(7,4));ax.bar(['CPU','CUDA'],[88.5467645,3.9556282],color=[L,P]);ax.set_ylabel('Seconds');chart('C23','Later long evidence fixture','performance','Separate WP4.6 campaign; do not merge with C21 into a pooled latency estimate.','wp4_6',fig)
a=read('tables/experiments/all_historical_comparisons.csv');a=a[a.population=='external'].set_index('candidate');fig,ax=plt.subplots(figsize=(8,4));ks=[k for k in models if k in a.index];ax.bar([names[models.index(k)] for k in ks],a.loc[ks,'f1'],color=[colors[models.index(k)] for k in ks]);ax.set_ylim(0,1);ax.set_ylabel('F1');ax.tick_params(axis='x',rotation=25);chart('C24','External domain diagnostic','results','RAGBench TechQA n=314 with provider-generated adherence labels; not independent human validation.','wp3_4/reports/external_eval_acquisition.json',fig)
shots=[('S01','Workspace','release/home-workspace.png','Illustrative recorded interface view.'),('S02','Reference entry','release/reference-dialog.png','Illustrative recorded reference-entry dialog.'),('S03','CPU live result','live-cpu-result.png','Recorded genuine engineering inference; not benchmark evidence.'),('S04','CPU evidence display','live-cpu-sources.png','Recorded genuine engineering evidence display.'),('S05','CUDA mixed case','cuda_mixed.png','Recorded genuine CUDA engineering fixture.'),('S06','Abstention and Unicode','live-abstention-unicode.png','Recorded genuine missing-evidence and Unicode workflow.')]
for id,title,f,cap in shots:
 src=R/'wp4_6/screenshots'/f;dst=W/'figures/screenshots'/(id+'.png');(shutil.copyfile(src,dst) if src.exists() else None);assert dst.exists();idx.append({'id':id,'title':title,'category':'screenshots','caption':cap,'sources':str(src.relative_to(R)).replace('\\','/'),'png':str(dst.relative_to(W)).replace('\\','/'),'pdf':'','svg':'','editable_source':'Original unmodified raster screenshot'})
 fordest=W/'presentation-assets/screenshots'/dst.name;shutil.copyfile(dst,fordest)
(W/'visualization-catalog/FIGURE_INDEX.json').write_text(json.dumps(idx,indent=2));pd.DataFrame(idx).to_csv(W/'visualization-catalog/FIGURE_INDEX.csv',index=False)
(W/'source/diagram-sources/DIAGRAM_SPECIFICATIONS.json').write_text(json.dumps(S,indent=2))
(W/'source/report-build/DESIGN_SYSTEM.json').write_text(json.dumps({'paper':'A4','body':'Times New Roman','headings':'Arial','purple':P,'accent':G,'chart_font':'DejaVu Sans','SVG':'editable text','PNG_dpi':300,'score_warning':'Fusion score is not a calibrated probability'},indent=2))
print('Generated',len(idx),'indexed assets',flush=True)




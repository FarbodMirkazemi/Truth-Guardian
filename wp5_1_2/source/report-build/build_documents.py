"""Build all publication formats from shared, source-traced Markdown and CSVs."""
from pathlib import Path
import sys, json, re, csv, subprocess, shutil, html
R=Path.cwd(); W=R/'wp5_1_2'; sys.path.insert(0,str(W/'internal/build-deps'))
import pandas as pd, pypandoc
from PIL import Image
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
PANDOC=pypandoc.get_pandoc_path()
TITLE='Truth Guardian: Evidence-Relative Hallucination Detection with Specialized Encoders, Natural Language Inference and Score Fusion'
I=json.loads((W/'visualization-catalog/FIGURE_INDEX.json').read_text()); idx={a['id']:a for a in I}
read=lambda p:pd.read_csv(W/p)
tables={}
def tab(id,title,path,cols,rename=None,df=None,note=''):
 d=read(path) if df is None else df.copy();d=d[cols]; d=d.rename(columns=rename or {})
 d.to_csv(W/'tables'/f'{id}.csv',index=False)
 def fmt(x):
  if pd.isna(x):return '—'
  if isinstance(x,float):
   if 0<abs(x)<1e-4:return f'{x:.3e}'
   return f'{x:,.0f}' if x.is_integer() else f'{x:.6f}'
  return str(x).replace('_',' ').replace('|','/')
 heads=list(d);s='\n**Table '+id+'. '+title+'**\n\n'+'| '+' | '.join(heads)+' |\n'+'| '+' | '.join(['---']*len(heads))+' |\n'
 s+='\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in d.itertuples(index=False,name=None))+'\n\n'
 s+='*'+(note or 'Source: '+path+'. Full-precision values are retained in the accompanying CSV.')+'*\n\n'
 tables[id]={'title':title,'markdown':s,'source':path,'csv':'tables/'+id+'.csv'}
tab('T01','Frozen response splits','tables/datasets/frozen_splits.csv',['split','responses','positive','negative','source_groups'],{'split':'Split','responses':'Responses','positive':'Positive','negative':'Negative','source_groups':'Sources'})
tab('T02','Original corrected WP1 extraction units','tables/datasets/preprocessing_units.csv',['split','chunks','claims','checkable','uncertain','nli_over_budget'],{'split':'Split','chunks':'Chunks','claims':'Claims','checkable':'Checkable','uncertain':'Uncertain','nli_over_budget':'Over budget'})
tab('T03','Active logical neural parameter inventory','tables/models/active_neural_parameters.csv',['model','total_parameters','fitting_trainable_parameters'],{'model':'Component','total_parameters':'Logical parameters','fitting_trainable_parameters':'Locally trainable'},note='Recorded component counts, summed as 1,463,194,900. Blank NLI training counts are not inferred. Classifiers are additional.')
tab('T04','Completed final training runs','tables/models/final_training_configurations.csv',['name','mode','lr','train_rows','steps_completed','steps_target'],{'name':'Run','mode':'Adaptation','lr':'Encoder LR','train_rows':'Fit rows','steps_completed':'Updates','steps_target':'Target'},note='Source: per-run config.json and complete.json; seed 20261213, micro-batch 1, effective batch 4, maximum 3,072 tokens. LR values are rounded here; exact scientific notation is in CSV.')
m=read('tables/models/common_test_model_comparison.csv');names=['wp31','wp32','wp33','clean_hybrid','lettuce_large','equal_weight_fusion'];d=m.set_index('candidate').loc[names].reset_index()
tab('T05','Principal historical common-Test comparison','tables/models/common_test_model_comparison.csv',['candidate','precision','recall','f1','auroc'],{'candidate':'Model','precision':'Precision','recall':'Recall','f1':'F1','auroc':'AUROC'},d,note='n=2,672 shared scored responses; positive hallucination; own frozen thresholds; historical exposure applies.')
d=read('tables/experiments/final_metrics.csv').T.reset_index();d.columns=['Metric','Value'];tab('T06','Final frozen operating point','tables/experiments/final_metrics.csv',['Metric','Value'],df=d,note='Common historical Test; threshold 0.502388896556772, greater than or equal. Matrix entries are response counts.')
tab('T07','Controlled retrieval diagnostic','tables/experiments/retrieval_ablation.csv',['condition','n','precision','recall','f1'],{'condition':'Evidence condition','n':'Responses','precision':'Precision','recall':'Recall','f1':'F1'},note='Same 60 pilot_dev responses; fixed Clean Hybrid classifier, calibration and threshold; 1,788 new NLI pairs. No human relevance assessment.')
tab('T08','Paired source-bootstrap F1 intervals','tables/statistics/original_cluster_intervals.csv',['comparison','f1_delta_low','f1_delta_high','mcnemar_exact_p_descriptive'],{'comparison':'Comparator','f1_delta_low':'95% lower','f1_delta_high':'95% upper','mcnemar_exact_p_descriptive':'McNemar p'},note='2,000 replicates, 450 source groups, seed 20261215. Pointwise intervals. McNemar p-values are response-level descriptive tests and ignore source dependence; exact values in CSV.')
d=read('tables/performance/wp4_4_5_matched_device_benchmark.csv').set_index('device')[['startup_seconds','first_browser_api_seconds','warm_median_seconds','medium_evidence_seconds','long_evidence_seconds','long_response_seconds','multiple_references_seconds']].T.reset_index();d.columns=['Measurement','CPU (s)','CUDA (s)'];tab('T09','Matched WP4.4–4.5 latency campaign','tables/performance/wp4_4_5_matched_device_benchmark.csv',list(d),df=d,note='Single recorded host; warm short median n=6. Different rows are different fixtures, not repeated estimates of the same population.')
tab('T10','Source-grouped research roles','tables/datasets/research_roles.csv',['split','role','responses','positive','source_groups'],{'split':'Outer split','role':'Role','responses':'Responses','positive':'Positive','source_groups':'Sources'})
tab('T11','All recorded training runs','tables/models/all_recorded_training_runs.csv',['run','mode','task','lr','actual_steps','train_rows'],{'run':'Run','mode':'Adaptation','task':'Task','lr':'LR','actual_steps':'Updates','train_rows':'Rows'})
tab('T12','Input-withholding results','tables/experiments/input_ablations.csv',['condition','n','f1','specificity','auroc'],{'condition':'Condition','n':'Responses','f1':'F1','specificity':'Specificity','auroc':'AUROC'})
tab('T13','AUROC bootstrap intervals','tables/statistics/original_cluster_intervals.csv',['comparison','auroc_delta_low','auroc_delta_high','discordant_fusion_wrong','discordant_comparator_wrong'],{'comparison':'Comparator','auroc_delta_low':'95% lower','auroc_delta_high':'95% upper','discordant_fusion_wrong':'Fusion wrong only','discordant_comparator_wrong':'Comparator wrong only'})
tab('T14','Genuine near-threshold error records','tables/experiments/threshold_proximity_error_ids.csv',['sample_id','label','score','error','distance'],{'sample_id':'Response ID','label':'Gold label','score':'Fusion score','error':'Error type','distance':'Threshold distance'})
allm=read('tables/experiments/all_historical_comparisons.csv')
for j,(pop,d) in enumerate(allm.groupby('population'),15):
 tab('T'+str(j),pop.replace('_',' ').title()+' complete model comparison','tables/experiments/all_historical_comparisons.csv',['candidate','n','precision','recall','f1','auroc','accuracy'],{'candidate':'Model','n':'N','precision':'Precision','recall':'Recall','f1':'F1','auroc':'AUROC','accuracy':'Accuracy'},d,note='Shared scored intersection within this population; own frozen thresholds. Full metric columns and exposure fields remain in the 53-row source CSV.')
extra={
'T19':('Encoder architecture comparison',['Family','Layers','Hidden','Heads','FFN','Native limit'],[['ModernBERT base',22,768,12,1152,8192],['Lettuce Large',28,1024,16,2624,8192]],'Actual pinned encoder configurations; native limit is not the deployment window budget.'),
'T20':('Metric interpretation',['Measure','Unit','Threshold','Meaning'],[['Accuracy','Response','Fixed','Fraction of labels matched'],['Hallucination F1','Response','Fixed','Positive precision/recall harmonic mean'],['Macro F1','Response','Fixed','Equal mean of class F1'],['AUROC','Response score','Across cutoffs','Positive/negative ranking'],['AP','Response score','Across cutoffs','Recall-increment weighted precision'],['Coverage','Response','Scoring eligibility','Scored divided by assigned']],'Equations (7)–(11); AP is not trapezoidal PR area.'),
'T21':('Inspected error observations',['ID','Observed outcome','Evidence type','Interpretation status'],[[9078,'False positive, 0.502663','Attributes plus reviews','Fragmented support mechanism is hypothetical'],[2738,'False positive, 0.503064','Long event narrative','Benchmark disagreement retained'],[11289,'False negative, 0.498908','Structured attributes and reviews','Gold subtle unsupported qualifier at [0,38)']],'Original response_training.parquet rows inspected contextually; concise paraphrases, not a human-adjudicated taxonomy.'),
'T22':('Engineering verification scopes',['Evidence','Recorded scope','Interpretation'],[['Runtime manifest','176 files','Identity, not accuracy'],['Release checksums','25 files','ZIP unchanged'],['Recovery preservation','3 checkpoints','Historical recovery retained'],['Release tests','129 = 122 + 7','Overlapping campaign'],['Mock browser checks','19 checks','Mocked behavior'],['Genuine browser fixtures','8 per device; 7 scored','Includes missing evidence'],['Closeout regression','88 passed','Do not sum as unique with 129']],'Source: FINAL_ENGINEERING_CLOSEOUT.md and original campaign receipts. Current publication-preservation receipt is separate.'),
'T23':('Runtime conditions',['Component','Recorded configuration','Condition'],[['Host','Windows 11; 16 GB RAM','Memory headroom required'],['CPU','i5-13420H; 12 logical','Short fixture may be faster'],['GPU','RTX 4050 Laptop; 6141 MiB','CUDA longer-input advantage'],['Python / torch','3.12.9 / 2.6.0+cu124','Prepared isolated environment'],['Transformers / sklearn','4.48.3 / 1.7.2','Pinned runtime'],['Queue','1 worker; 2 waiting','Bounded workload'],['Assets','External pinned models','Not bundled in application ZIP']],'Recorded deployment environment, not minimum universal system requirements.'),
'T24':('Dataset roles and label provenance',['Resource','Actual unit/count','Role','Label provenance'],[['RAGTruth frozen','17722 responses','Fit/development/historical evaluation','Original dataset human'],['WP2.1 local synthesis','4320 fit + 1080 dev pairs','NLI adaptation','Programmatic synthetic'],['SNLI local subset','5100 NLI pairs','WP3.3 adaptation','Original dataset human'],['RAG-derived silver v2','13254 pairs','WP3.3 silver supervision','Programmatic silver'],['VitaminC diagnostic','300 NLI pairs','Post-lock diagnostic only','Dataset-provided labels'],['RAGBench TechQA','314 responses','External diagnostic only','Provider-generated adherence'],['AI240','240 annotation records','Excluded from model training','Project automated']],'Counts refer to different units and must not be added as one training-set size.')}
for id,(title,cols,rows,note) in extra.items():
 df=pd.DataFrame(rows,columns=cols);tab(id,title,'original sources identified in note',cols,df=df,note=note)

def figure(id,n):
 a=idx[id];im=Image.open(W/a['png']);wi,he=im.size;maxheight={'C12':7.2,'C20':5.8,'C07':5.2,'F02':5.8,'F11':5.8,'F16':5.4,'F05':3.5,'F06':3.5,'C10':4,'C11':4}.get(id,4.7);width=min(6.45,maxheight*wi/he)
 return f'\n![]({(W/a["png"]).as_posix()}){{width={width:.3f}in}}\n\n**Figure {n} ({id}). {a["title"]}.** {a["caption"]} Source: {a["sources"]}.\n\n'
body=(W/'source/report-build/report_body.md').read_text(encoding='utf-8-sig')
chapter=0;subsection=0;lines=[]
for line in body.splitlines():
 if line.startswith('# Chapter '):chapter=int(re.search(r'Chapter (\d+)',line)[1]);subsection=0
 if line.startswith('## ') and chapter:subsection+=1;line=f'## {chapter}.{subsection} '+line[3:]
 lines.append(line)
body='\n'.join(lines)+'\n';used=re.findall(r'\{\{([FCS]\d+)\}\}',body)
lists='# List of figures {.unnumbered}\n\n'+'\n\n'.join(f'{n}. {id} — {idx[id]["title"]}.' for n,id in enumerate(used,1))+'\n\n# List of tables {.unnumbered}\n\n'+'\n\n'.join(f'{id}. {tables[id]["title"]}.' for id in re.findall(r'\{\{(T\d+)\}\}',body))+'\n\n'
body=body.replace('{{LISTS}}',lists)
for n,id in enumerate(used,1):body=body.replace('{{'+id+'}}',figure(id,n))
for id,t in tables.items():body=body.replace('{{'+id+'}}',t['markdown'])
claims=list(csv.DictReader(open(W/'evidence/SCIENTIFIC_EVIDENCE_INVENTORY.csv',encoding='utf8')))
trace=f'\n# Appendix A — Project evidence concordance {{.unnumbered}}\n\nThe full claim inventory has {len(claims)} records, each with dataset, split, model, protocol, metric, result, limits and verification status. The following locators supplement the academic bibliography; sources remain in their original repository locations.\n\n'
for x in claims:
 if x['evidence_class']!='directly verified' or int(x['claim_id'][1:])>53:
  trace+=f'**{x["claim_id"]}. {x["claim_description"]}.** {x["supporting_source"]}. Report sections {x["report_section"]}. {x["limitations"]}.\n\n'
body=body.replace('# References {.unnumbered}',trace+'\n# References {.unnumbered}')
supp='''# Scope and navigation

This supplement preserves the detailed experimental ledger and reusable assets behind the main report. All results are recorded historical results or explicitly derived from saved predictions. There is no new fitting, threshold selection or model promotion. Human validation was not performed. Original upstream human labels, project silver/AI labels and external provider labels remain separate.

# Appendix B — Dataset roles and supervision

'''+tables['T10']['markdown']+'''
RAGTruth: 17,790 original responses, 68 exact duplicate removals, 17,722 frozen responses. Gold span total 14,289 is a different unit. WP2.1: 4,320 synthetic fit pairs and 1,080 synthetic development pairs from 600 sources. WP3.3: 5,100 SNLI human pairs; silver v1 7,091, silver v2 13,254. VitaminC: acquired 370,653 raw pairs; a post-lock 300-pair diagnostic only. RAGBench TechQA: 314 external responses in 157 source groups, 131 positive and 183 negative, using provider adherence labels. AI240: project automated annotation, excluded from model training. The exact acquisition revisions and raw file sizes are recorded in original dataset acquisition JSONs.

# Appendix C — Training and features

'''+tables['T11']['markdown']+'''
The final three runs use AdamW, weight decay 0.01, micro-batch one, accumulation four, clipped gradient norm one, CUDA bfloat16 autocast with FP32 parameters, and seed 20261213. Encoder LR is multiplied by five for heads. The linear schedule has 10% warmup. Checkpoint selection uses response F1 at 0.5 on 180 hash-selected development windows, including the token task. Loss task gates and token masks are specified in the main report. The twelve-run ledger records actual runs and does not imply all runs were promoted.

The complete 360-column feature dictionary is provided as tables/models/complete_hybrid_feature_dictionary.csv. Its three groups are 24 specialized, 329 NLI/response/evidence and seven typed diagnostics. Feature names and group assignments should be read from that file; they are not expanded into hundreds of unreadable columns in a printed table. Active logical parameter counts are in T03 and the full source CSV. Adapter file sizes, trainable counts and logical model counts are distinct.

# Appendix D — Complete comparative results

The following four tables reproduce all 53 model/population rows. Thresholds, assigned/own/common coverage, exposure fields, confusion matrices, AP, calibration diagnostics and additional metrics are retained in the complete machine-readable source CSV. A row is comparable only within its population and stated protocol. Historical Test has 2,672 scored of 2,693 assigned responses; excluded responses are not re-labeled.

'''+''.join(tables['T'+str(j)]['markdown'] for j in range(15,19))+'''
# Appendix E — Diagnostics and statistics

'''+tables['T12']['markdown']+tables['T13']['markdown']+tables['T14']['markdown']+'''
Bootstrap reproduction uses 450 source groups and 2,000 draws per comparison. For each draw sample 450 groups with replacement, concatenate every response in each sampled group, then compute paired fusion-minus-comparator F1 and AUROC. Reset RNG seed 20261215 for each comparator. Quantiles 0.025 and 0.975 form pointwise percentile intervals. The replay file records exact agreement to 1e-12. Its resampled deltas are available in source/chart-data/bootstrap_replay_deltas.csv. No training or search uncertainty is captured; intervals are not simultaneous. The six McNemar tests are descriptive because response-level independence is not established.

The MiniCheck pilot used 144 Train responses, 24 source groups. Mean group F1 was 0.746032, with gain −0.002818 and interval [−0.071018, 0.065467]. The fixed half-weight complement had F1 0.697452, gain −0.051398 and interval [−0.099209, −0.014180]. It was not expanded. VitaminC diagnostic accuracy/macro F1 were 0.716667/0.718279 for original NLI and 0.683333/0.686068 for the adapted variant, on 300 pairs. Neither diagnostic is an independent human-labeled response evaluation of the final fusion.

# Appendix F — API and operational contract

Verified service endpoints are GET /api/v1/health, GET /api/v1/ready, GET /api/v1/model and POST /api/v1/analyze. The Next.js proxy exposes only health, ready, model and analyze operations, and forwards to a fixed loopback backend. The analysis request waits for an internal future; no polling job-status endpoint is implemented. Readiness is distinct from health. Requests include question, answer and supplied references; results include model/policy identity, a non-probabilistic score when available, verdict, claims/evidence, spans and explicit status/errors. Missing evidence is not assigned a negative label. Host/origin rules, bounded input/work and memory-only work state are scope-limited controls. One inference worker and two waiting jobs bound work; native model execution is not generally force-cancellable.

Unicode offsets are validated against the original answer and converted to UTF-16 for JavaScript rendering. The interface's corrected-answer region is a non-generative preview, not a separately validated answer-generation system. No new external retrieval or correction capability is claimed.

# Appendix G — Reproducibility and attribution

Run extract_evidence.py and replay_statistics.py using the preserved release environment with pyarrow, pandas, NumPy, scipy and scikit-learn. Run generate_figures.py and build_documents.py using the bundled Python plus the task-local build dependencies listed in BUILD_REQUIREMENTS.txt. Tectonic compiles the editable LaTeX; Pandoc 3.9 creates DOCX with editable equations and IEEE bibliography. Microsoft Word renders the DOCX for visual review. Fonts are system Times New Roman and Arial, and Matplotlib DejaVu Sans. Font binaries are not redistributed. Graphviz diagrams retain DOT and SVG sources. First-time TeX/dependency preparation may require network access; this publication build is not an offline installation bundle.

The report bibliography contains 22 verified references. ACL/Crossref/arXiv metadata and the pinned local Lettuce card support their identities; a local-card verification is not mislabeled as a successful HTTP fetch. IEEE CSL comes from the official Citation Style Language style repository. Licensing and notices for all model/data/software resources remain governed by their upstream terms. No author roster, affiliations or organizer approval are invented.

The release ZIP, frozen policy, model manifest and all existing checkpoints are preserved. No Git commit, tag, branch, remote or application source is changed by this phase. Report and figure outputs remain under wp5_1_2. The evidence inventory and source hash index make important findings traceable without copying raw corpora or model weights. Complete research repository redistribution is not cleared.

# Appendix H — Additional figures and recorded screenshots

'''
unused=[a['id'] for a in I if a['id'] not in used]
for n,id in enumerate(unused,1):supp+=figure(id,'S'+str(n))
supp+='\n# Appendix I — Technical reference tables\n\n'+''.join(tables['T'+str(j)]['markdown'] for j in range(19,25))
supp+='\n# Appendix J — Conditions carried forward\n\nHistorical evaluation exposure; no new human validation; unknown independent generalization; uncalibrated fusion scores; conditional coverage; limited domain and rare-case evidence; constrained long-window and memory behavior; device-dependent precision; unresolved data/model/source redistribution rights; unverified eligibility/registration/submission status; incomplete roster; AI-assistance disclosure; and prepared-dependency/offline-installation requirements all remain in effect. The next phase is presentation preparation using the selected assets, not new model development.\n'
(W/'tables/TABLE_INDEX.json').write_text(json.dumps({k:{a:b for a,b in v.items() if a!='markdown'} for k,v in tables.items()},indent=2))

header=r'''\usepackage{amsmath,amssymb,booktabs,longtable,array,graphicx,float,caption,xcolor,titlesec,fancyhdr,xurl,needspace}
\definecolor{tgpurple}{HTML}{8053B1}
\titleformat{\section}{\Large\sffamily\bfseries\color{tgpurple}}{}{0em}{}
\titleformat{\subsection}{\large\sffamily\bfseries\color{tgpurple}}{}{0em}{}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\captionsetup{font=small,labelfont=bf}
\setlength{\emergencystretch}{3em}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small\sffamily Truth Guardian}\fancyhead[R]{\small\sffamily WP5.1 and WP5.2}\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0.2pt}
\setlength{\headheight}{15pt}
\floatplacement{figure}{H}
'''
(W/'source/report-build/header.tex').write_text(header)
ref=Document();sec=ref.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7);sec.top_margin=sec.bottom_margin=Cm(2.2);sec.left_margin=sec.right_margin=Cm(2.2)
for st in ref.styles:
 if st.type in [1,2]:
  st.font.name='Times New Roman';st.font.size=Pt(11)
for n,size in [('Title',22),('Heading 1',17),('Heading 2',13),('Heading 3',11)]:
 st=ref.styles[n];st.font.name='Arial';st.font.size=Pt(size);st.font.color.rgb=RGBColor.from_string('8053B1');st.paragraph_format.keep_with_next=True
ref.styles['Normal'].paragraph_format.space_after=Pt(6);ref.styles['Normal'].paragraph_format.line_spacing=1.08
ref.save(W/'source/report-build/reference.docx')

def build(name,title,content,out):
 meta='---\ntitle: "'+title+'"\nauthor: "Truth Guardian project — iWISE 2026 AI Challenge 4"\ndate: "Scientific documentation of v1.0.0-competition — 16 December 2026"\nlang: en-US\n---\n\n'
 md=out/(name+'.md');md.write_text(meta+content,encoding='utf8')
 common=[str(md),'--standalone','--toc','--toc-depth=2','--citeproc','--bibliography='+str(W/'report/references.bib'),'--csl='+str(W/'source/report-build/ieee.csl')]
 tex=out/(name+'.tex')
 subprocess.run([PANDOC,*common,'-t','latex','-o',str(tex),'-V','documentclass=article','-V','papersize=a4','-V','geometry:margin=22mm','-V','mainfont=Times New Roman','-V','sansfont=Arial','-V','fontsize=11pt','-V','colorlinks=true','-V','linkcolor=tgpurple','-H',str(W/'source/report-build/header.tex')],check=True)
 s=tex.read_text(encoding='utf8');s=s.replace(r'\def\fps@figure{htbp}',r'\def\fps@figure{H}')
 cover=r'\begin{titlepage}\centering\vspace*{15mm}\includegraphics[width=125mm]{'+(W/'branding/print-assets/primary-horizontal.pdf').as_posix()+r'}\par\vspace{18mm}{\Huge\sffamily\bfseries\color{tgpurple}'+title.replace(':',r':\par\vspace{4mm}')+r'\par}\vspace{18mm}{\large iWISE 2026 — AI Challenge 4\par}\vspace{7mm}{\large Scientific report and visualization package\par WP5.1 and WP5.2\par}\vfill{\normalsize Frozen release v1.0.0-competition\par 16 December 2026\par}\end{titlepage}'
 s=s.replace(r'\maketitle',cover)
 s=s.replace(r'\tableofcontents',r'\tableofcontents\clearpage')
 s=s.replace(r'\section{Chapter ',r'\Needspace{100pt}\section{Chapter ')
 for tid,table in tables.items():
  if table['markdown'] not in content:continue
  rows=len(read('tables/'+tid+'.csv'));rows=rows if 'Scientific_Report' in name else min(rows,4);need=52+15*(rows+1)
  s=s.replace(r'\textbf{Table '+tid+'.',r'\Needspace{'+str(need)+r'pt}\textbf{Table '+tid+'.')
 s=re.sub(r'(?<!\S)(wp\d(?:\\_\d+)*(?:/[A-Za-z0-9_.\\/-]+)+)',lambda m:r'\nolinkurl{'+m[1].rstrip('.').replace(r'\_','_')+'}'+('.' if m[1].endswith('.') else ''),s)
 # Do not nest commands inside bibliography URLs containing checkpoint hashes.
 s=re.sub(r'(?<![/{A-Za-z0-9])[0-9a-f]{40,64}\b',lambda m:r'\nolinkurl{'+m[0]+'}',s)
 s=re.sub(r'(?<!\S)(engineering\\_closeout/[A-Za-z0-9_.\\/-]+)',lambda m:r'\nolinkurl{'+m[1].rstrip('.').replace(r'\_','_')+'}'+('.' if m[1].endswith('.') else ''),s)
 s=re.sub(r'(?<!\S)((?:tables|source)/[A-Za-z0-9_.\\/-]+)',lambda m:r'\nolinkurl{'+m[1].rstrip('.').replace(r'\_','_')+'}'+('.' if m[1].endswith('.') else ''),s)
 s=re.sub(r'(\\includegraphics\[[^\n]+\]\{[^\n]+\})\s*\n\s*(\\textbf\{Figure [\s\S]*?)(?=\n\n)',lambda m:'\\begin{figure}[H]\n\\centering\n'+m[1]+'\n\\caption*{'+m[2]+'}\n\\end{figure}',s)
 # Native vector figures in PDF; retain high-resolution PNG for editable Word.
 for a in I:
  if a['pdf']:s=s.replace((W/a['png']).as_posix(),(W/a['pdf']).as_posix())
 s=s.replace(r'\begin{longtable}',r'\small\begin{longtable}').replace(r'\end{longtable}',r'\end{longtable}\normalsize')
 tex.write_text(s,encoding='utf8')
 docmd=W/'internal'/(name+'_docx.md');tags=re.findall(r'\tag\{(\d+)\}',content)
 docmd.write_text(meta+re.sub(r'\tag\{\d+\}','',content),encoding='utf8')
 docx=out/(name+'.docx');args=[PANDOC,str(docmd),'--standalone','--toc','--toc-depth=2','--citeproc','--bibliography='+str(W/'report/references.bib'),'--csl='+str(W/'source/report-build/ieee.csl'),'--reference-doc='+str(W/'source/report-build/reference.docx'),'-o',str(docx)]
 subprocess.run(args,check=True)
 d=Document(docx)
 titlep=d.paragraphs[0];lp=titlep.insert_paragraph_before();lp.alignment=1;lp.paragraph_format.space_before=Pt(35);lp.paragraph_format.space_after=Pt(28);lp.add_run().add_picture(str(W/'branding/master/primary-horizontal.png'),width=Inches(5))
 titlep.alignment=1;titlep.paragraph_format.space_after=Pt(30)
 for p in d.paragraphs[2:4]:p.alignment=1
 for sdtp in d._element.body.xpath('.//w:sdt/w:sdtContent/w:p')[:1]:
  pp=sdtp.get_or_add_pPr();el=OxmlElement('w:pageBreakBefore');pp.append(el)
 # Page numbering, repeating table heads, and native equation numbering.
 for sec in d.sections:
  sec.page_width=Cm(21);sec.page_height=Cm(29.7);sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Cm(2.2)
  h=sec.header.paragraphs[0];h.text='Truth Guardian                                      WP5.1 and WP5.2';h.style='Header'
  p=sec.footer.paragraphs[0];p.alignment=1;fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');p._p.append(fld)
 for table in d.tables:
  trpr=table.rows[0]._tr.get_or_add_trPr();el=OxmlElement('w:tblHeader');trpr.append(el)
  for i,row in enumerate(table.rows):
   for cell in row.cells:
    for p in cell.paragraphs:
     for r in p.runs:r.font.size=Pt(9)
    if i==0:
     sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'F0E9FA');cell._tc.get_or_add_tcPr().append(sh)
 for n,p in enumerate([p for p in d.paragraphs if p._p.xpath('.//m:oMathPara')]):
  if n<len(tags):p.add_run('   ('+tags[n]+')')
 for i,p in enumerate(d.paragraphs):
  if p.style.name=='TOC Heading':p.paragraph_format.page_break_before=True
  if p.style.name=='Heading 1' and p.text in ['Abstract','Scope and navigation']:p.paragraph_format.page_break_before=True
  if p.text.startswith('Figure ') or p.text.startswith('Table '):p.paragraph_format.keep_with_next=p.text.startswith('Table ');p.style='Caption'
  if p._p.xpath('.//w:drawing'):
   p.paragraph_format.keep_with_next=True;p.alignment=1
 d.save(docx)
 import runpy
 runpy.run_path(str(W/'source/report-build/finalize_docx.py'))['finalize'](docx)
 print('BUILT sources',name,'words',len(re.findall(r'\b[\w-]+\b',content)),flush=True)
 return {'name':name,'words_including_captions_tables':len(re.findall(r'\b[\w-]+\b',content)),'figures':used if 'Scientific_Report' in name else unused,'tables':[k for k in tables if tables[k]['markdown'] in content]}

stats=[build('Truth_Guardian_Scientific_Report',TITLE,body,W/'report')]
if '--only-main' not in sys.argv:stats.append(build('Truth_Guardian_Supplementary_Material','Truth Guardian: Technical and Scientific Supplement',supp,W/'supplementary'))
else:stats+=json.loads((W/'verification/DOCUMENT_BUILD_METADATA.json').read_text())[1:]
(W/'verification/DOCUMENT_BUILD_METADATA.json').write_text(json.dumps(stats,indent=2))
print('Pandoc',PANDOC,flush=True)


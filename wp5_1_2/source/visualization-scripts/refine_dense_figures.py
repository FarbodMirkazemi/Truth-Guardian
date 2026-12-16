"""Readable print layouts for the three dense multi-model figures."""
from pathlib import Path
import sys,json
W=Path.cwd()/'wp5_1_2';sys.path.insert(0,str(W/'internal/build-deps'))
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'savefig.dpi':300})
idx=json.loads((W/'visualization-catalog/FIGURE_INDEX.json').read_text());by={x['id']:x for x in idx};m=pd.read_csv(W/'tables/models/common_test_model_comparison.csv').set_index('candidate');ids=['wp31','wp32','wp33','clean_hybrid','lettuce_large','equal_weight_fusion'];names=['WP3.1','WP3.2','WP3.3','Clean\nHybrid','Lettuce\nLarge','Final\nfusion']
def save(id,fig):
 fig.tight_layout(rect=(0,0,1,.95));stem=(W/by[id]['png']).with_suffix('')
 for ext in ['png','svg','pdf']:fig.savefig(stem.with_suffix('.'+ext),bbox_inches='tight',facecolor='white')
 plt.close(fig);by[id]['editable_source']='source/visualization-scripts/refine_dense_figures.py';stem.with_suffix('.metadata.json').write_text(json.dumps(by[id],indent=2))
metrics=['accuracy','balanced_accuracy','precision','recall','f1','macro_f1','auroc','average_precision'];values=m.loc[ids,metrics].T.to_numpy();fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(values,cmap='Purples',vmin=0,vmax=1,aspect='auto');ax.set_yticks(range(8),['Accuracy','Balanced accuracy','Precision','Recall','F1','Macro F1','AUROC','Average precision']);ax.set_xticks(range(6),names,fontsize=11)
for (i,j),v in np.ndenumerate(values):ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=12,color='white' if v>.67 else '#241a30')
fig.suptitle('Common historical Test metrics',fontsize=16,color='#8053b1');save('C07',fig)
fig,axs=plt.subplots(3,2,figsize=(8,9))
for ax,k,n in zip(axs.flat,ids,[s.replace('\n',' ') for s in names]):
 a=m.loc[k];mat=np.array([[a.tn,a.fp],[a.fn,a.tp]],int);ax.imshow(mat,cmap='Purples');ax.set_xticks([0,1],['Predicted −','Predicted +'],fontsize=10);ax.set_yticks([0,1],['Actual −','Actual +'],fontsize=10);ax.set_title(n,fontsize=13)
 for (i,j),v in np.ndenumerate(mat):ax.text(j,i,str(v),ha='center',va='center',fontsize=14,color='white' if v>mat.max()/2 else '#8053b1')
fig.suptitle('Confusion matrices',fontsize=16,color='#8053b1');save('C12',fig)
a=pd.read_csv(W/'tables/statistics/original_cluster_intervals.csv');fig,axs=plt.subplots(2,1,figsize=(8,7))
for ax,metric in zip(axs,['f1','auroc']):
 for i,row in a.iterrows():
  lo=row[metric+'_delta_low'];hi=row[metric+'_delta_high'];point=m.loc['equal_weight_fusion',metric]-m.loc[row['comparison'],metric];ax.plot([lo,hi],[i,i],color='#8053b1',lw=2.5);ax.scatter([point],[i],color='#8053b1',s=30)
 ax.axvline(0,color='gray',ls=':');ax.set_yticks(range(len(a)),[x.replace('_',' ') for x in a.comparison],fontsize=11);ax.set_xlabel('Fusion − comparator: '+metric.upper(),fontsize=12);ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
fig.suptitle('Paired source bootstrap intervals',fontsize=16,color='#8053b1');save('C20',fig)
(W/'visualization-catalog/FIGURE_INDEX.json').write_text(json.dumps(idx,indent=2));pd.DataFrame(idx).to_csv(W/'visualization-catalog/FIGURE_INDEX.csv',index=False)

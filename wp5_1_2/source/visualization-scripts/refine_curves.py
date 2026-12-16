"""Update only ROC/PR assets to distinguish curves in grayscale."""
from pathlib import Path
import sys,json
W=Path.cwd()/'wp5_1_2';sys.path.insert(0,str(W/'internal/build-deps'))
import pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#322640','svg.fonttype':'none','pdf.fonttype':42,'savefig.dpi':300})
ids=['wp31','wp32','wp33','clean_hybrid','lettuce_large','equal_weight_fusion'];names=['WP3.1','WP3.2','WP3.3','Clean Hybrid','Lettuce Large','Final fusion'];colors=['#c2b5d6','#a68cbe','#8963ad','#258b89','#b96b20','#8053b1'];styles=['-','--',':','-.',(0,(5,1,1,1)),(0,(7,2))]
for id,file,x,y,title in [('C10','roc_curves.csv','fpr','tpr','ROC curves'),('C11','pr_curves.csv','recall','precision','Precision recall curves')]:
 data=pd.read_csv(W/'source/chart-data'/file);fig,ax=plt.subplots(figsize=(7,5))
 for k,n,c,ls in zip(ids,names,colors,styles):
  a=data[data.model==k];ax.plot(a[x],a[y],label=n,color=c,linestyle=ls)
 if id=='C10':ax.plot([0,1],[0,1],':',color='gray')
 else:ax.axhline(943/2672,ls=':',color='gray',label='Prevalence')
 ax.set(xlabel=x,ylabel=y,xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8);fig.suptitle(title,fontsize=14,color='#8053b1');fig.tight_layout(rect=(0,0,1,.95));stem=W/'figures/results'/(id+'_'+title.lower().replace(' ','_'))
 for ext in ['png','pdf','svg']:fig.savefig(stem.with_suffix('.'+ext),bbox_inches='tight',facecolor='white')
 plt.close(fig)

"""Faithful fixed-prediction replay of original 2,000 source-cluster resamples."""
from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.metrics import roc_auc_score
from scipy.stats import binomtest
R=Path.cwd();W=R/'wp5_1_2';D=pd.read_parquet(R/'wp3_4/predictions/all_policy_evaluation.parquet');d=D[D.population.eq('test')];ids=sorted(set.intersection(*(set(d[d.method.eq(n)].sample_id) for n in d.method.unique())));by={n:d[d.method.eq(n)].set_index('sample_id').loc[ids].copy() for n in d.method.unique()};a=by['lettuce_large'].copy();a['score']=.5*a.score+.5*by['clean_hybrid'].score;a['decision']=a.score>=.502388896556772;y=a.label.to_numpy();pa=a.decision.to_numpy(bool);unique=np.unique(a.source_id.to_numpy());indices=[np.flatnonzero(a.source_id.to_numpy()==g) for g in unique];original=json.loads((R/'wp3_6/statistical_comparisons.json').read_text());result={};samples=[]
for name,old in original.items():
 b=by[name];pb=b.decision.to_numpy(bool);s=a.score.to_numpy();t=b.score.to_numpy();rng=np.random.default_rng(20261215);deltas=[]
 for iteration in range(2000):
  ix=np.concatenate([indices[k] for k in rng.integers(0,len(indices),len(indices))]);yy=y[ix];aa=pa[ix];bb=pb[ix];f=lambda p:2*np.sum(p&yy.astype(bool))/max(1,np.sum(p)+np.sum(yy));delta=[f(aa)-f(bb),roc_auc_score(yy,s[ix])-roc_auc_score(yy,t[ix])];deltas.append(delta);samples.append({'comparator':name,'replicate':iteration+1,'f1_delta':delta[0],'auroc_delta':delta[1]})
 fci=np.quantile(np.array(deltas)[:,0],[.025,.975]);aci=np.quantile(np.array(deltas)[:,1],[.025,.975]);assert np.allclose(fci,old['f1_delta_CI95'],atol=1e-12,rtol=0) and np.allclose(aci,old['auroc_delta_CI95'],atol=1e-12,rtol=0)
 wa=pa!=y;wb=pb!=y;ab=int(np.sum(wa&~wb));ba=int(np.sum(~wa&wb));p=float(binomtest(ab,ab+ba,.5).pvalue);assert [ab,ba]==old['discordant'] and abs(p-old['mcnemar_exact_p'])<1e-12
 result[name]={'replicates':2000,'source_groups':len(unique),'f1_delta_CI95':fci.tolist(),'auroc_delta_CI95':aci.tolist(),'mcnemar_exact_p':p,'all_match_original':True};print(name,'2000 replicas verified',flush=True)
(W/'verification/STATISTICAL_REPLAY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');pd.DataFrame(samples).to_csv(W/'source/chart-data/bootstrap_replay_deltas.csv',index=False)

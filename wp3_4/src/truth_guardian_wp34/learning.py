"""Pure, deterministic policy and inference features; labels never enter features."""
import numpy as np
from sklearn.metrics import f1_score

def threshold(y,s,objective='f1',pmin=.75,rmin=.75):
 y=np.asarray(y,dtype=int);s=np.asarray(s,float);order=np.argsort(-s,kind='stable');ss=s[order];yy=y[order];tp=np.cumsum(yy);fp=np.cumsum(1-yy);fn=sum(y)-tp;tn=len(y)-sum(y)-fp;last=np.r_[ss[1:]!=ss[:-1],True];precision=tp/np.maximum(1,tp+fp);recall=tp/max(1,sum(y));f=2*tp/np.maximum(1,2*tp+fp+fn)
 values={'f1':f,'f2':5*tp/np.maximum(1,5*tp+4*fn+fp),'accuracy':(tp+tn)/len(y),'balanced_accuracy':.5*(recall+tn/max(1,len(y)-sum(y)))}[objective]
 eligible=np.flatnonzero(last&(precision>=pmin)&(recall>=rmin));feasible=bool(len(eligible))
 if not feasible:eligible=np.flatnonzero(last)
 j=max(eligible,key=lambda j:(values[j],min(precision[j],recall[j]),ss[j]));return float(ss[j]),feasible

def specialized_features(outputs):
 out={}
 for name,p in sorted(outputs.items()):
  out[name+'_response']=float(p['raw_score']);tokens=p.get('tokens',[]);a=np.array([t['score'] for t in tokens]);out[name+'_has_localizer']=float(bool(len(a)))
  for tag,fn in [('mean',np.mean),('max',np.max),('std',np.std),('q90',lambda x:np.quantile(x,.9)),('top3',lambda x:np.mean(sorted(x,reverse=True)[:3])),('positive_fraction',lambda x:np.mean(x>=.5))]:out[name+'_token_'+tag]=float(fn(a)) if len(a) else 0.
 return out

def calibrated(scores,artifact):
 s=np.clip(np.asarray(scores,float),1e-7,1-1e-7);method=artifact['method'];model=artifact.get('model')
 if method=='raw':return s
 if method=='isotonic':return np.clip(model.predict(s),0,1)
 logits=np.log(s/(1-s))
 if method=='platt':return model.predict_proba(logits[:,None])[:,1]
 return 1/(1+np.exp(-logits/float(model)))

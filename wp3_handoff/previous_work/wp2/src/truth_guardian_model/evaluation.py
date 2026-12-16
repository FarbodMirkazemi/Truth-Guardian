"""Granularity-aware evaluation; pair accuracy requires actual pair labels."""
import numpy as np
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,balanced_accuracy_score,confusion_matrix,roc_auc_score,average_precision_score

def binary_metrics(targets,scores,threshold):
    y=np.asarray(targets,dtype=int);s=np.asarray(scores,dtype=float)
    if len(y)!=len(s) or not len(y) or not np.isfinite(s).all():raise ValueError('invalid metric inputs')
    pred=(s>=threshold).astype(int)
    return {'n':len(y),'threshold':float(threshold),'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),'macro_f1':float(f1_score(y,pred,average='macro',labels=[0,1],zero_division=0)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist(),'confusion_labels':['no_annotated_hallucination','annotated_hallucination'],'auroc':float(roc_auc_score(y,s)) if len(set(y))==2 else None,'pr_auc_average_precision':float(average_precision_score(y,s)) if len(set(y))==2 else None}

def select_threshold(targets,scores):
    results=[binary_metrics(targets,scores,t) for t in np.linspace(0,1,101)]
    return max(results,key=lambda r:(r['macro_f1'],r['balanced_accuracy'],-abs(r['threshold']-.5))),results

def interval_overlap(predicted,gold):
    """Character-set overlap, unioning overlapping/discontiguous original source spans."""
    def chars(spans):return {i for s in spans for i in range(int(s['start']),int(s['end']))}
    p,g=chars(predicted),chars(gold);tp=len(p&g)
    precision=tp/len(p) if p else (1. if not g else 0.);recall=tp/len(g) if g else (1. if not p else 0.)
    ps={(int(s['start']),int(s['end'])) for s in predicted};gs={(int(s['start']),int(s['end'])) for s in gold}
    return {'predicted_characters':len(p),'gold_characters':len(g),'true_positive_characters':tp,'precision':precision,'recall':recall,'f1':2*precision*recall/(precision+recall) if precision+recall else 0.,'exact_span_matches':len(ps&gs),'predicted_spans':len(ps),'gold_spans':len(gs)}

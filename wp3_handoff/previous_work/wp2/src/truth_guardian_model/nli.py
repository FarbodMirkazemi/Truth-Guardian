"""Model-specific, budgeted, batched pretrained NLI. Premise always precedes hypothesis."""
from contextlib import nullcontext
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from .common import ROOT,read_json,identity

LABELS=('entailment','contradiction','neutral')
def label_mapping(config):
    mapping={str(label).lower():int(i) for i,label in config.id2label.items()}
    if set(mapping)!=set(LABELS) or set(mapping.values())!={0,1,2}:raise ValueError('explicit three-class NLI mapping required')
    reverse={str(k).lower():int(v) for k,v in config.label2id.items()}
    if any(reverse.get(k)!=v for k,v in mapping.items()):raise ValueError('inconsistent label mapping')
    return mapping

class NLIEngine:
    def __init__(self,key='minilm',device=None,batch_size=16,max_tokens=512,precision='auto'):
        if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size<1:raise ValueError('invalid batch size')
        if not isinstance(max_tokens,int) or max_tokens<8:raise ValueError('invalid max token budget')
        meta=read_json(ROOT/'manifests/models.json')[key]
        self.key=key;self.model_id=meta['model_id'];self.revision=meta['revision'];self.batch_size=batch_size
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.startswith('cuda') and not torch.cuda.is_available():self.device='cpu'
        if precision not in ('auto','fp32'):raise ValueError('invalid precision')
        self.mixed=self.device.startswith('cuda') and precision=='auto'
        started=time.perf_counter();self.tokenizer=AutoTokenizer.from_pretrained(meta['local_path'],local_files_only=True,use_fast=True)
        self.model=AutoModelForSequenceClassification.from_pretrained(meta['local_path'],local_files_only=True,trust_remote_code=False).to(self.device).eval()
        self.mapping=label_mapping(self.model.config)
        # RoBERTa reserves two positional indices; DeBERTa uses its configured 512 positions.
        positional=self.model.config.max_position_embeddings-(2 if self.model.config.model_type=='roberta' else 0)
        self.max_tokens=min(max_tokens,int(self.tokenizer.model_max_length),positional)
        self.loading_seconds=time.perf_counter()-started;self.parameters=sum(p.numel() for p in self.model.parameters())
        self.identity=identity({'model_id':self.model_id,'revision':self.revision,'mapping':self.mapping,'max_tokens':self.max_tokens,'mixed':self.mixed,'version':'1.0.0'})

    def infer(self,pairs):
        if not isinstance(pairs,list):raise TypeError('pairs must be a list')
        out=[];valid=[]
        for i,p in enumerate(pairs):
            rec={**p,'model_id':self.model_id,'model_revision':self.revision,'engine_identity':self.identity,'tokenizer_revision':self.revision,'truncated':False,'raw_logits':None,**{k+'_logit':None for k in LABELS},**{k+'_score':None for k in LABELS},'predicted_nli_label':None}
            if not isinstance(p.get('premise'),str) or not isinstance(p.get('hypothesis'),str):raise ValueError('premise and hypothesis must be text')
            if not p['premise'].strip() or not p['hypothesis'].strip():
                rec.update(inference_status='missing_evidence' if not p['premise'].strip() else 'invalid_hypothesis',token_count=0);out.append(rec);continue
            enc=self.tokenizer(p['premise'],p['hypothesis'],truncation=False,add_special_tokens=True)
            n=len(enc['input_ids']);rec.update(token_count=n,max_tokens=self.max_tokens)
            if n>self.max_tokens:rec['inference_status']='over_budget'
            else:rec['inference_status']='pending';valid.append((i,enc))
            out.append(rec)
        valid.sort(key=lambda x:len(x[1]['input_ids']))
        self._run(valid,out)
        return out

    def _run(self,valid,out):
        start=0;batch_size=self.batch_size
        while start<len(valid):
            batch=valid[start:start+batch_size]
            try:
                inputs=self.tokenizer.pad([e for _,e in batch],padding=True,return_tensors='pt').to(self.device)
                with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16) if self.mixed else nullcontext():
                    logits=self.model(**inputs).logits.float()
                if not torch.isfinite(logits).all():raise FloatingPointError('non-finite logits')
                probs=logits.softmax(-1).cpu().numpy();raw=logits.cpu().numpy()
                for (index,_),l,p in zip(batch,raw,probs):
                    rec=out[index];rec.update(inference_status='ok',raw_logits=l.tolist())
                    for label,j in self.mapping.items():rec[label+'_logit']=float(l[j]);rec[label+'_score']=float(p[j])
                    rec['predicted_nli_label']=max(LABELS,key=lambda k:rec[k+'_score'])
                start+=len(batch)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size==1:
                    self.model.to('cpu');self.device='cpu';self.mixed=False
                else:batch_size=max(1,batch_size//2)

    def metadata(self):
        return {'model_id':self.model_id,'revision':self.revision,'parameters':self.parameters,'mapping':self.mapping,'max_tokens':self.max_tokens,'device':self.device,'mixed_precision':self.mixed,'loading_seconds':self.loading_seconds,'batch_size':self.batch_size,'identity':self.identity,'scores':'uncalibrated softmax'}

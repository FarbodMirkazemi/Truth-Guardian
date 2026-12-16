from common import *
import time,numpy as np,torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
class NativeEngine:
    def __init__(self,key,batch_size=4):
        self.key=key;self.meta=read(ROOT/'manifests'/f'{key}.json');self.batch_size=batch_size;self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.tokenizer=AutoTokenizer.from_pretrained(self.meta['local_path'],local_files_only=True,use_fast=True)
        t=time.perf_counter();self.model=AutoModelForSequenceClassification.from_pretrained(self.meta['local_path'],local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16 if self.device=='cuda' else torch.float32).to(self.device).eval();self.load_seconds=time.perf_counter()-t
        self.binary=key=='minicheck';self.mapping={'unsupported':0,'supported':1} if self.binary else {str(v).lower():int(k) for k,v in self.model.config.id2label.items()}
        if self.binary:assert self.model.config.num_labels==2
        else:assert set(self.mapping)=={'entailment','contradiction','neutral'}
        self.max_tokens=min(512,self.model.config.max_position_embeddings-(2 if self.model.config.model_type=='roberta' else 0),int(self.tokenizer.model_max_length))
    def infer(self,pairs):
        out=[];valid=[]
        for i,p in enumerate(pairs):
            enc=self.tokenizer(p['premise'],p['hypothesis'],truncation=False,add_special_tokens=True);n=len(enc['input_ids'])
            r={**p,'inference_status':'over_budget' if n>self.max_tokens else 'pending','token_count':n,'max_tokens':self.max_tokens,'model_id':self.meta['model_id'],'model_revision':self.meta['revision'],'truncated':False,'raw_logits':None,'native_scores':None,'predicted_label':None};out.append(r)
            if n<=self.max_tokens:valid.append((i,enc))
        valid.sort(key=lambda x:len(x[1]['input_ids']))
        a=0;batch_size=self.batch_size
        while a<len(valid):
            bb=valid[a:a+batch_size]
            try:
                inputs=self.tokenizer.pad([e for i,e in bb],return_tensors='pt').to(self.device)
                with torch.inference_mode():logits=self.model(**inputs).logits.float();scores=logits.softmax(-1)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size==1:raise
                batch_size=max(1,batch_size//2);continue
            assert torch.isfinite(logits).all()
            for (i,_),logit,score in zip(bb,logits.cpu().tolist(),scores.cpu().tolist()):
                names={k:float(score[j]) for k,j in self.mapping.items()};out[i].update(inference_status='ok',raw_logits=logit,native_scores=names,predicted_label=max(names,key=names.get))
            a+=len(bb)
        return out
class ThreeClassNativeEngine(NativeEngine):
    def __init__(self,key='deberta_large',batch_size=32):
        super().__init__(key,batch_size);assert not self.binary
        self.revision=self.meta['revision'];self.identity=hashlib.sha256(json.dumps([self.meta['model_id'],self.revision,'fp16-native-v1',self.max_tokens]).encode()).hexdigest()
    def infer(self,pairs):
        out=super().infer(pairs)
        for r in out:
            for label in ['entailment','contradiction','neutral']:r[label+'_score']=r['native_scores'][label] if r['native_scores'] else None
            r['predicted_nli_label']=r['predicted_label'];r['engine_identity']=self.identity
        return out
    def metadata(self):return {'model_id':self.meta['model_id'],'revision':self.revision,'mapping':self.mapping,'device':self.device,'precision':'fp16','max_tokens':self.max_tokens,'batch_size':self.batch_size,'identity':self.identity}

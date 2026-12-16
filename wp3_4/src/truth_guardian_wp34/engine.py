"""Local specialized inference; gold-free inputs, original response offsets and raw logits."""
import pathlib,json,hashlib,time,gc,collections
import numpy as np,torch
from transformers import AutoTokenizer,AutoConfig,AutoModelForTokenClassification
from .encoding import encode_windows,spans_from_tokens
from .model import JointDetector,collate
def digest(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
class Engine:
 def __init__(self,root,kind,device='cuda',max_length=4096):
  self.root=pathlib.Path(root);self.kind=kind;self.device=device;self.max_length=max_length;self.fresh=kind.startswith('trained/');start=time.perf_counter()
  if self.fresh:
   folder=self.root/'models'/kind;self.config=json.loads((folder/'config.json').read_text());base=self.root/'models'/self.config['base'];self.tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True);self.model=JointDetector(base,self.config['mode'],device=device);task=self.config['task'];ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
   if task=='response':
    for p in self.model.token_head.parameters():p.requires_grad=False
   if task=='token':
    for p in self.model.response_head.parameters():p.requires_grad=False
   expected={n for n,p in self.model.named_parameters() if p.requires_grad};assert expected==set(ck['state_dict']);result=self.model.load_state_dict(ck['state_dict'],strict=False);assert not result.unexpected_keys;self.task=task;self.counts=self.model.counts();asset=[digest(base/'model.safetensors'),digest(folder/'best.pt'),digest(base/'tokenizer.json')]
  else:
   folder=self.root/'models'/kind;self.config=json.loads((folder/'config.json').read_text());self.tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True);c=AutoConfig.from_pretrained(folder,local_files_only=True);c.reference_compile=False;self.model=AutoModelForTokenClassification.from_pretrained(folder,config=c,local_files_only=True,trust_remote_code=False,attn_implementation='sdpa').to(device);assert self.model.config.num_labels==2;self.task='token';self.counts={'total_parameters':sum(p.numel() for p in self.model.parameters()),'trainable_parameters':0,'mode':'external_inference','RAGTruth_preexposure':True};asset=[digest(folder/'model.safetensors'),digest(folder/'tokenizer.json')]
  self.model.eval();self.identity=hashlib.sha256(json.dumps([kind,asset,digest(__file__),digest(pathlib.Path(__file__).with_name('encoding.py')),digest(pathlib.Path(__file__).with_name('model.py')),device,max_length,'fp32_params_bfloat16_autocast' if device=='cuda' else 'fp32']).encode()).hexdigest();self.loading_seconds=time.perf_counter()-start
 def predict(self,question,context,answer,official_prompt=None):
  start=time.perf_counter()
  if not answer.strip():return {'status':'no_answer','raw_score':None,'token_score':None,'tokens':[],'spans':[],'windows':[],'engine_identity':self.identity}
  if not context.strip():return {'status':'missing_evidence','raw_score':None,'token_score':None,'tokens':[],'spans':[],'windows':[],'engine_identity':self.identity}
  windows=encode_windows(self.tokenizer,question,context,answer,self.max_length,official_prompt);per=collections.defaultdict(list);window_outputs=[];response=[]
  for w in windows:
   x,_=collate([w],self.device,self.tokenizer.pad_token_id)
   with torch.inference_mode():
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.device=='cuda'):
     if self.fresh:rl,tl=self.model(**x)
     else:tl=self.model(input_ids=x['input_ids'],attention_mask=x['attention_mask']).logits;rl=None
    tl=tl.float();assert bool(torch.isfinite(tl).all());probs=tl.softmax(-1)[0,:,1].cpu().numpy();logits=tl[0].cpu().numpy();rr=None if rl is None or self.task=='token' else float(rl.float().softmax(-1)[0,1]);response.append(rr)
   for ok,offset,score,logit in zip(w['answer_mask'],w['answer_offsets'],probs,logits):
    if ok:per[tuple(offset)].append({'score':float(score),'logits':logit.tolist()})
   window_outputs.append({'answer_start':w['answer_start'],'answer_end':w['answer_end'],'context_start':w['context_start'],'context_end':w['context_end'],'context_complete':w['context_complete'],'token_count':w['window_tokens'],'response_logits':None if rl is None or self.task=='token' else rl.float()[0].cpu().tolist(),'response_score':rr})
  tokens=[{'start':a,'end':z,'text':answer[a:z],'score':max(v['score'] for v in values),'score_min':min(v['score'] for v in values),'score_mean':float(np.mean([v['score'] for v in values])),'raw_logits_by_window':[v['logits'] for v in values]} for (a,z),values in sorted(per.items())] if self.task!='response' else [];risk=max([t['score'] for t in tokens],default=None);raw=risk if self.task=='token' else max(v for v in response if v is not None);spans=spans_from_tokens(answer,[(t['start'],t['end']) for t in tokens],[t['score'] for t in tokens]);return {'status':'ok' if raw is not None else 'unassessable','raw_score':raw,'token_score':risk,'tokens':tokens,'spans':spans,'windows':window_outputs,'engine_identity':self.identity,'context_window_aggregation':'max hallucination probability; original current official transformer behavior; full-context native records have one window','response_coverage':1. if any(w['answer_complete'] for w in windows) else len(set(k for t in tokens for k in range(t['start'],t['end'])))/max(1,len(answer)),'seconds':time.perf_counter()-start}
 def close(self):
  self.model.to('cpu');del self.model;gc.collect()
  if self.device=='cuda':torch.cuda.empty_cache()

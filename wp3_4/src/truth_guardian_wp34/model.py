"""Fresh ModernBERT response/token heads; explicit partial/full/native-LoRA adaptation."""
import torch,math
from transformers import AutoModel,AutoConfig
class LoRALinear(torch.nn.Module):
 def __init__(self,base,rank=8):
  super().__init__();self.base=base;self.a=torch.nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device));self.b=torch.nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device));torch.nn.init.kaiming_uniform_(self.a,a=math.sqrt(5));self.dropout=torch.nn.Dropout(.05);self.scale=2.
 @property
 def weight(self):return self.base.weight
 @property
 def bias(self):return self.base.bias
 def forward(self,x):return self.base(x)+(self.dropout(x)@self.a.T@self.b.T)*self.scale
class JointDetector(torch.nn.Module):
 def __init__(self,base,mode='partial',rank=8,device='cpu'):
  super().__init__();config=AutoConfig.from_pretrained(base,local_files_only=True);config.reference_compile=False;config._attn_implementation='sdpa';self.encoder=AutoModel.from_pretrained(base,config=config,local_files_only=True,trust_remote_code=False,attn_implementation='sdpa');h=config.hidden_size;self.response_head=torch.nn.Linear(h*3,2);self.token_head=torch.nn.Linear(h,2);self.dropout=torch.nn.Dropout(.1)
  for p in self.encoder.parameters():p.requires_grad=mode=='full'
  if mode=='partial':
   for layer in self.encoder.layers[-4:]:
    for p in layer.parameters():p.requires_grad=True
   for p in self.encoder.final_norm.parameters():p.requires_grad=True
  if mode=='lora':
   for layer in self.encoder.layers:
    layer.attn.Wqkv=LoRALinear(layer.attn.Wqkv,rank);layer.attn.Wo=LoRALinear(layer.attn.Wo,rank)
  self.mode=mode;self.rank=rank;self.to(device)
 def forward(self,input_ids,attention_mask,answer_mask):
  hidden=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state;mask=answer_mask.bool();den=mask.sum(1,keepdim=True).clamp(min=1);mean=(hidden*mask[:,:,None]).sum(1)/den;maximum=hidden.masked_fill(~mask[:,:,None],-1e4).max(1).values;maximum=torch.where(mask.any(1)[:,None],maximum,torch.zeros_like(maximum));pooled=torch.cat([hidden[:,0],mean,maximum],-1);return self.response_head(self.dropout(pooled)),self.token_head(self.dropout(hidden))
 def counts(self):return {'total_parameters':sum(p.numel() for p in self.parameters()),'trainable_parameters':sum(p.numel() for p in self.parameters() if p.requires_grad),'mode':self.mode,'rank':self.rank if self.mode=='lora' else None}
def collate(rows,device,pad_id=50283):
 n=max(len(r['input_ids']) for r in rows);ids=[];attention=[];answer=[];labels=[]
 for r in rows:
  k=n-len(r['input_ids']);ids.append(list(r['input_ids'])+[pad_id]*k);attention.append(list(r['attention_mask'])+[0]*k);answer.append(list(r['answer_mask'])+[0]*k);labels.append(list(r.get('token_labels',[-100]*len(r['input_ids'])))+[-100]*k)
 return {'input_ids':torch.tensor(ids,dtype=torch.long,device=device),'attention_mask':torch.tensor(attention,dtype=torch.long,device=device),'answer_mask':torch.tensor(answer,dtype=torch.bool,device=device)},torch.tensor(labels,dtype=torch.long,device=device)

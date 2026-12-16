"""Offline selected-checkpoint loader. Reuses tested WP2 inference, not notebooks."""
from common import *
import time,torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from truth_guardian_model.nli import NLIEngine,label_mapping
class PortableEngine(NLIEngine):
    def __init__(self,bundle,device=None,batch_size=8):
        bundle=Path(bundle);meta=read(bundle/'bundle.json')
        for name,digest in meta['files'].items():
            assert sha(bundle/name)==digest,'Model bundle checksum mismatch: '+name
        self.key=meta['key'];self.model_id=meta['model_id'];self.revision=meta['revision'];self.batch_size=batch_size
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu');self.mixed=self.device.startswith('cuda');self.max_tokens=512
        start=time.perf_counter();self.tokenizer=AutoTokenizer.from_pretrained(bundle/'checkpoint',local_files_only=True,use_fast=True)
        dtype=torch.float16 if self.key=='large' and self.mixed else torch.float32
        self.model=AutoModelForSequenceClassification.from_pretrained(bundle/'checkpoint',local_files_only=True,trust_remote_code=False,torch_dtype=dtype).to(self.device)
        if meta.get('adapter'):
            obj=torch.load(bundle/meta['adapter'],map_location='cpu',weights_only=True);assert obj['base_revision']==self.revision
            loaded=self.model.load_state_dict(obj['state_dict'],strict=False);assert not loaded.unexpected_keys
        self.model.eval();self.mapping=label_mapping(self.model.config)
        self.max_tokens=min(512,int(self.tokenizer.model_max_length),self.model.config.max_position_embeddings-(2 if self.model.config.model_type=='roberta' else 0))
        self.loading_seconds=time.perf_counter()-start;self.parameters=sum(p.numel() for p in self.model.parameters());self.identity=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()

def shared_claim(decision,chunks,rankings=None):
    """Tested migration from internal evidence_ids to shared evidence objects."""
    by={c['chunk_id']:c for c in chunks};ranks={e['chunk_id']:e for e in (rankings or [])}
    ids=list(decision.get('evidence_ids',[]));assert all(i in by for i in ids),'Unknown evidence identifier'
    out={**decision,'evidence':[{**by[i],**{k:ranks[i][k] for k in ['score','rank','retriever'] if i in ranks and k in ranks[i]}} for i in ids],'risk_score':None}
    assert all(k in out for k in ['claim_id','verdict','evidence','confidence','risk_score'])
    return out

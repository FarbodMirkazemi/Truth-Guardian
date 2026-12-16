"""Operational retrieval scores only, never factual labels or calibrated probabilities."""
import re,time
import numpy as np
from common import *
from truth_guardian.schema import Chunk,Claim
from truth_guardian.retrieval.bm25 import BM25Retriever
def bm25(query,chunks):
    cc=[Chunk(**{'sample_id':c.get('sample_id','retrieval_request'),**{k:c[k] for k in Chunk.__dataclass_fields__ if k in c}}) for c in chunks]
    model=BM25Retriever(idf_mode='local');model.prepare(cc)
    return model.score(Claim('q','s',0,query,0,len(query)),cc)
FIELD_TERMS={'WiFi':['wifi','wi-fi','wireless'],'RestaurantsTakeOut':['takeout','take out','to go'],'RestaurantsGoodForGroups':['groups','group'],'RestaurantsReservations':['reservation','booking'],'OutdoorSeating':['outdoor','outside'],'Ambience':['ambiance','ambience','casual','romantic','intimate','classy','upscale','trendy'],'BusinessParking':['parking','park','valet','garage'],'hours':['hours','opens','closes','monday','tuesday','wednesday','thursday','friday','saturday','sunday']}
def field_bonus(query,chunks):
    q=query.lower();out=[]
    for c in chunks:
        path=str(c.get('field_path',''));out.append(float(any(field in path and any(term in q for term in words) for field,words in FIELD_TERMS.items())))
    return np.array(out)
def rrf(scores,k=60):
    out=np.zeros(len(scores[0]))
    for score in scores:
        order=np.argsort(-np.asarray(score),kind='stable');out[order]+=1/(k+np.arange(1,len(order)+1))
    return out
class Encoder:
    def __init__(self,path,device='cpu',instruction=False):
        from sentence_transformers import SentenceTransformer
        self.model=SentenceTransformer(str(path),device=device,local_files_only=True);self.model.max_seq_length=256;self.instruction=instruction;self.cache={}
    def encode(self,texts,query=False):
        actual=[('Represent this sentence for searching relevant passages: '+t) if query and self.instruction else t for t in texts]
        missing=list(dict.fromkeys(t for t in actual if t not in self.cache))
        if missing:
            windows=[];owners=[]
            for i,text in enumerate(missing):
                enc=self.model.tokenizer(text,add_special_tokens=False,return_offsets_mapping=True,truncation=False);offsets=enc['offset_mapping']
                if len(offsets)<=250:windows.append(text);owners.append(i)
                else:
                    for j in range(0,len(offsets),250):
                        subset=offsets[j:j+250];windows.append(text[subset[0][0]:subset[-1][1]]);owners.append(i)
            vec=self.model.encode(windows,batch_size=32,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True)
            mat=np.zeros((len(missing),vec.shape[1]),dtype='float32');np.add.at(mat,owners,vec);mat/=np.maximum(np.linalg.norm(mat,axis=1,keepdims=True),1e-12)
            self.cache.update(zip(missing,mat))
        return np.stack([self.cache[t] for t in actual])
    def score(self,query,chunks):return self.encode([c['text'] for c in chunks])@self.encode([query],query=True)[0]
def rankings(query,chunks,enc=None,bge=None):
    b=bm25(query,chunks);result={'bm25':b,'structured_bm25':b+field_bonus(query,chunks)*max(float(b.max()),1.)}
    if enc:
        s=enc.score(query,chunks);result.update(semantic=s,hybrid=.5*(b/max(float(b.max()),1e-8))+.5*((s+1)/2),rrf=rrf([b,s]))
    if bge:
        s=bge.score(query,chunks);result.update(bge=s,bge_rrf=rrf([b,s]),structured_bge_rrf=rrf([b,s])+field_bonus(query,chunks)*.01)
    return result

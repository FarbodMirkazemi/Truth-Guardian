"""Explicit tokenizer budgets. No truncation and no network access at inference."""
import json
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def encoder_tokenizer():
    from transformers import AutoTokenizer
    meta=json.loads((Path(__file__).resolve().parents[2]/'manifests/model.json').read_text())
    return AutoTokenizer.from_pretrained(meta['local_path'],local_files_only=True,use_fast=True)

def count_tokens(text, tokenizer=None):
    return len((tokenizer or encoder_tokenizer())(text,add_special_tokens=True,truncation=False)['input_ids'])

def split_budget(text, budget, overlap, tokenizer=None):
    tok=tokenizer or encoder_tokenizer()
    overhead=tok.num_special_tokens_to_add(pair=False)
    if budget<=overhead or overlap<0 or overlap>=budget-overhead: raise ValueError('invalid token window')
    enc=tok(text,add_special_tokens=False,return_offsets_mapping=True,truncation=False)
    offsets=enc['offset_mapping']; start=0; capacity=budget-overhead
    while start<len(offsets):
        stop=min(len(offsets),start+capacity)
        a,b=offsets[start][0],offsets[stop-1][1]
        # Re-tokenization at a wordpiece boundary may change length; verify actual substring.
        while count_tokens(text[a:b],tok)>budget:
            stop-=1
            if stop<=start: raise ValueError('single token cannot fit budget')
            b=offsets[stop-1][1]
        yield a,b
        if stop==len(offsets):break
        start=max(start+1,stop-overlap)

def prepare_nli(claim, evidence, tokenizer=None, max_tokens=512, groups=None):
    """Unlabelled pairs/groups, with overlength inputs retained and explicitly rejected."""
    tok=tokenizer or encoder_tokenizer()
    by_id={e['chunk_id']:e for e in evidence}
    candidates=[[e['chunk_id']] for e in evidence]+list(groups or [])
    out=[]
    for ids in candidates:
        if not ids or len(set(ids))!=len(ids) or any(i not in by_id for i in ids): raise ValueError('invalid evidence group')
        premise='\n'.join(by_id[i]['text'] for i in ids)
        hypothesis=claim.get('contextualized_text') or claim['claim_text']
        n=len(tok(premise,hypothesis,add_special_tokens=True,truncation=False)['input_ids'])
        out.append({'evidence_ids':ids,'premise':premise,'hypothesis':hypothesis,'token_count':n,'max_tokens':max_tokens,'status':'ready' if n<=max_tokens else 'over_budget','truncated':False,'nli_label':None})
    return {'status':'candidates' if evidence else 'missing_evidence','tokenizer':getattr(tok,'name_or_path','injected'),'pairs_and_groups':out}

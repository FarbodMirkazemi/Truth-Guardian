"""Gold-free pair construction, exact answer offsets, and bounded overlap windows."""
import re
def _chunks(tokenizer,text,budget,overlap):
 e=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True,truncation=False);off=e['offset_mapping']
 if not off:return [(0,0,'')]
 if len(off)<=budget:return [(0,len(text),text)]
 out=[];step=max(1,budget-overlap)
 for i in range(0,len(off),step):
  ss=off[i:i+budget];a,z=ss[0][0],ss[-1][1];out.append((a,z,text[a:z]))
  if i+budget>=len(off):break
 return out
def encode_windows(tokenizer,question,context,answer,max_length=3072,official_prompt=None,max_windows=32):
 prefix=question+'\n' if official_prompt is None else '';body=context if official_prompt is None else official_prompt;full=tokenizer(prefix+body,answer,return_offsets_mapping=True,truncation=False);length=len(full['input_ids']);windows=[]
 if length<=max_length:parts=[(0,len(answer),answer,0,len(body),body)]
 else:
  qn=len(tokenizer(prefix,add_special_tokens=False)['input_ids']);ans_chunks=_chunks(tokenizer,answer,min(1536,max_length//2),64);parts=[]
  for aa,az,atext in ans_chunks:
   an=len(tokenizer(atext,add_special_tokens=False)['input_ids']);budget=max_length-qn-an-8
   if budget<32:raise ValueError('Question/answer window leaves no safe evidence budget')
   for ca,cz,ctext in _chunks(tokenizer,body,budget,min(128,budget//4)):parts.append((aa,az,atext,ca,cz,ctext))
 if len(parts)>max_windows:raise ValueError(f'Explicit window resource limit: required {len(parts)}, permitted {max_windows}')
 for aa,az,atext,ca,cz,ctext in parts:
  e=tokenizer(prefix+ctext,atext,return_offsets_mapping=True,truncation=False);assert len(e['input_ids'])<=max_length
  seq=e.sequence_ids();offsets=[];mask=[]
  for sid,(a,z) in zip(seq,e['offset_mapping']):
   ok=sid==1 and z>a;mask.append(int(ok));offsets.append([aa+a,aa+z] if ok else [0,0])
  windows.append({'input_ids':e['input_ids'],'attention_mask':e['attention_mask'],'answer_mask':mask,'answer_offsets':offsets,'answer_start':aa,'answer_end':az,'context_start':ca,'context_end':cz,'context_complete':ca==0 and cz==len(body),'answer_complete':aa==0 and az==len(answer),'full_input_tokens':length,'window_tokens':len(e['input_ids'])})
 return windows
def align_labels(window,gold_spans,valid=True):
 labels=[]
 for mask,(a,z) in zip(window['answer_mask'],window['answer_offsets']):labels.append(int(any(z>s['start'] and a<s['end'] for s in gold_spans)) if mask and valid else -100)
 return labels
def spans_from_tokens(answer,offsets,scores,threshold=.5):
 result=[]
 for (a,z),score in sorted(zip(offsets,scores),key=lambda x:x[0]):
  if score<threshold or z<=a:continue
  if result and (a<=result[-1]['end'] or answer[result[-1]['end']:a].isspace()):
   result[-1]['end']=max(result[-1]['end'],z);result[-1]['score']=max(result[-1]['score'],float(score));result[-1]['text']=answer[result[-1]['start']:result[-1]['end']]
  else:result.append({'start':int(a),'end':int(z),'text':answer[a:z],'score':float(score)})
 return result

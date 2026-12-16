"""Conservative typed and explicitly named structured-business comparisons.

No rule assigns dataset labels or overrides the response model. Unknown is explicit.
"""
import ast,json,re
from .typed_verification import verify as typed_verify,time_value

def structured_source(context):
 if len(context)>1000000:return None
 text=context.strip()
 for suffix in ['\\nOverview:','\nOverview:']:
  if text.endswith(suffix):text=text[:-len(suffix)].rstrip()
 try:data=json.loads(text)
 except (ValueError,TypeError):
  try:data=ast.literal_eval(text)
  except (ValueError,SyntaxError,RecursionError):return None
 return data if isinstance(data,dict) and isinstance(data.get('name'),str) else None

def verify(answer,context):
 base=typed_verify(answer,context);data=structured_source(context);comparisons=list(base['comparisons'])
 if data is not None:
  name=data['name'];subject=re.escape(name);patterns=[('business_stars',rf'{subject} (?:has a rating of|is rated) ([0-5](?:\.\d+)?) (?:out of 5 )?stars',float)]
  for key,pattern,cast in patterns:
   for m in re.finditer(pattern,answer,re.I):
    value=data.get(key)
    if not isinstance(value,(int,float)) or isinstance(value,bool):continue
    val=cast(m[1]);relationship='supported' if abs(float(value)-val)<1e-8 else 'contradicted';comparisons.append({'subject':name,'attribute':key,'relationship':relationship,'claim_span':{'start':m.start(),'end':m.end(),'text':m[0]},'evidence_json_pointer':'/'+key,'evidence_value':value,'scope':'Named business rating only; never review_stars'})
  attributes=data.get('attributes') or {}
  for key,positive,negative in [('RestaurantsReservations','accepts reservations','does not accept reservations'),('OutdoorSeating','offers outdoor seating','does not offer outdoor seating'),('RestaurantsTakeOut','offers takeout','does not offer takeout')]:
   value=attributes.get(key)
   if type(value) is not bool:continue
   for phrase,claim in [(positive,True),(negative,False)]:
    for m in re.finditer(subject+' '+re.escape(phrase)+r'(?=[.!?;]|$)',answer,re.I):comparisons.append({'subject':name,'attribute':key,'relationship':'supported' if value==claim else 'contradicted','claim_span':{'start':m.start(),'end':m.end(),'text':m[0]},'evidence_json_pointer':'/attributes/'+key,'evidence_value':value})
  for m in re.finditer(subject+r' opens at (\d{1,2}(?::\d{1,2})?\s*(?:[ap]\.?m\.?)?) on (Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)(?=[.!?;]|$)',answer,re.I):
   weekday=m[2].capitalize();hours=(data.get('hours') or {}).get(weekday)
   if not isinstance(hours,str) or not re.fullmatch(r'\d{1,2}:\d{1,2}-\d{1,2}:\d{1,2}',hours):continue
   try:a=time_value(m[1]);b=time_value(hours.split('-')[0]);rel='supported' if a.low==b.low else 'contradicted'
   except ValueError:continue
   comparisons.append({'subject':name,'attribute':'opening_clock','weekday':weekday,'relationship':rel,'claim_span':{'start':m.start(),'end':m.end(),'text':m[0]},'evidence_json_pointer':'/hours/'+weekday,'evidence_value':hours})
 states=[p['relationship'] for p in comparisons];state='ambiguous' if 'ambiguous' in states or 'supported' in states and 'contradicted' in states else 'contradicted' if 'contradicted' in states else 'supported' if states and all(x=='supported' for x in states) else base['state']
 return {'state':state,'comparisons':comparisons,'high_confidence_contradiction':False,'automatic_override_enabled':False,'reason':'Typed WP3.3 rules retained; structured extensions require exact named entity, explicit predicate, typed non-null value and JSON path. Conflicting frames remain uncertain. Diagnostic features only.'}

def features(answer,context):
 v=verify(answer,context);c=v['comparisons'];return {'typed_'+k:float(v['state']==k) for k in ['supported','contradicted','ambiguous','insufficient_evidence','not_applicable']}|{'typed_comparisons':float(len(c)),'typed_structured_comparisons':float(sum('evidence_json_pointer' in x for x in c))}

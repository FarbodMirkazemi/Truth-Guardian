"""Conservative context-aligned factual verification. Unknown alignment never means false."""
from __future__ import annotations
import re,datetime,calendar
from dataclasses import dataclass,asdict
from decimal import Decimal,InvalidOperation
WORDS={'zero':0,'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'nine':9,'ten':10,'eleven':11,'twelve':12,'thirteen':13,'fourteen':14,'fifteen':15,'sixteen':16,'seventeen':17,'eighteen':18,'nineteen':19,'twenty':20,'thirty':30,'forty':40,'fifty':50,'sixty':60,'seventy':70,'eighty':80,'ninety':90}
SCALES={'hundred':100,'thousand':1000,'million':1000000,'billion':1000000000}
NUMBER=r'(?:[+-]?\d+(?:,\d{3})*(?:\.\d+)?|(?:'+ '|'.join(WORDS)+r'|hundred|thousand|million|billion|half|quarter)(?:[ -]+(?:'+ '|'.join(WORDS)+r'|hundred|thousand|million|billion|and))*)'
UNITS={'m':('length',1),'meter':('length',1),'metre':('length',1),'km':('length',1000),'kilometer':('length',1000),'kilometre':('length',1000),'cm':('length',.01),'centimeter':('length',.01),'mm':('length',.001),'mile':('length',1609.344),'ft':('length',.3048),'foot':('length',.3048),'feet':('length',.3048),'kg':('mass',1000),'kilogram':('mass',1000),'g':('mass',1),'gram':('mass',1),'mg':('mass',.001),'pound':('mass',453.59237),'lb':('mass',453.59237),'hour':('duration',3600),'minute':('duration',60),'second':('duration',1),'usd':('currency:USD',1),'dollar':('currency:USD',1),'eur':('currency:EUR',1),'euro':('currency:EUR',1),'gbp':('currency:GBP',1),'percent':('ratio',.01),'percentage':('ratio',.01),'%':('ratio',.01),'ratio':('ratio',1)}
def number(text):
 text=text.lower().strip().replace(',','')
 try:return Decimal(text)
 except InvalidOperation:pass
 if text=='half':return Decimal('.5')
 if text=='quarter':return Decimal('.25')
 total=0;current=0
 for word in re.split(r'[ -]+',text):
  if word=='and':continue
  if word in WORDS:current+=WORDS[word]
  elif word=='hundred':current=max(1,current)*100
  elif word in SCALES:total+=max(1,current)*SCALES[word];current=0
  else:raise ValueError('Unrecognized number')
 return Decimal(total+current)
def entity(text):return re.sub(r'\s+',' ',re.sub(r'^(?:the\s+)?(?:fictional\s+)?','',text.strip().lower())).strip(' .,:')
def attr(text):
 text=re.sub(r'\s+',' ',text.lower().strip(' .,:'))
 return text[:-1] if text.endswith('s') and not text.endswith('ss') else text
@dataclass
class Value:
 low:Decimal
 high:Decimal
 dimension:str
 low_open:bool=False
 high_open:bool=False
 negated:bool=False
def parse_value(text,attribute=''):
 original=text;text=text.lower().strip().rstrip('.');negative=bool(re.match(r'not\b',text));text=re.sub(r'^not\s+','',text);currency=None
 if text.startswith(('$','£','€')):currency={'$':'USD','£':'GBP','€':'EUR'}[text[0]];text=text[1:]
 ratio=re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)\s*',text)
 if ratio:
  denominator=Decimal(ratio[2]);assert denominator!=0;v=Decimal(ratio[1])/denominator;return Value(v,v,'ratio',negated=negative)
 comparator=re.match(r'(at least|at most|more than|greater than|less than|fewer than|over|under|>=|<=|>|<)\s*',text);op=comparator[1] if comparator else None
 if comparator:text=text[comparator.end():]
 m=re.fullmatch(r'(?P<n>'+NUMBER+r')(?:\s*(?:to|–|—|-)\s*(?P<hi>'+NUMBER+r'))?\s*(?P<unit>[a-zA-Z%]+)?',text,re.I)
 if not m:raise ValueError('Unrecognized or ambiguous value: '+original)
 lo=number(m['n']);hi=number(m['hi']) if m['hi'] else lo;unit=(m['unit'] or '').lower();unit=unit[:-1] if unit.endswith('s') and unit not in ['usd'] else unit
 if currency:dimension,factor='currency:'+currency,1
 elif unit in UNITS:dimension,factor=UNITS[unit]
 elif unit:dimension,factor='count:'+attr(unit),1
 else:dimension,factor=('ratio',1) if any(w in attribute for w in ['ratio','fraction','proportion','percentage','share','rate']) else ('scalar',1)
 lo*=Decimal(str(factor));hi*=Decimal(str(factor));assert lo<=hi
 if op in ['at least','>=']:hi=Decimal('Infinity')
 if op in ['more than','greater than','over','>']:return Value(lo,Decimal('Infinity'),dimension,True,False,negative)
 if op in ['at most','<=']:lo=Decimal('-Infinity')
 if op in ['less than','fewer than','under','<']:return Value(Decimal('-Infinity'),hi,dimension,False,True,negative)
 return Value(lo,hi,dimension,negated=negative)
def date_value(text):
 text=text.strip().rstrip('.')
 numeric=re.fullmatch(r'(\d{1,2})/(\d{1,2})/(\d{4})',text)
 if numeric and int(numeric[1])<=12 and int(numeric[2])<=12 and numeric[1]!=numeric[2]:raise ValueError('Ambiguous day/month order')
 for fmt in ['%Y-%m-%d','%B %d, %Y','%b %d, %Y','%d %B %Y','%d %b %Y','%m/%d/%Y']:
  try:d=datetime.datetime.strptime(text,fmt).date();v=Decimal(d.toordinal());return Value(v,v,'date')
  except ValueError:pass
 if re.fullmatch(r'(?:18|19|20|21)\d{2}',text):
  y=int(text);return Value(Decimal(datetime.date(y,1,1).toordinal()),Decimal(datetime.date(y,12,31).toordinal()),'date')
 raise ValueError('Ambiguous date')
def time_value(text):
 m=re.fullmatch(r'(\d{1,2})(?::(\d{1,2}))?\s*([ap]\.?m\.?)?',text.strip().lower().rstrip('.'))
 if not m:raise ValueError('Invalid clock')
 h=int(m[1]);minute=int(m[2] or 0)
 if m[3]:
  if not 1<=h<=12:raise ValueError('Invalid 12h clock')
  h=h%12+(12 if m[3].startswith('p') else 0)
 if not 0<=h<24 or not 0<=minute<60:raise ValueError('Invalid clock')
 v=Decimal(h*60+minute);return Value(v,v,'clock')
def relation(evidence,claim):
 if evidence.dimension!=claim.dimension:return 'ambiguous'
 if evidence.low==evidence.high and claim.low==claim.high and evidence.low!=claim.low and evidence.dimension in ['length','mass','duration'] and abs(evidence.low-claim.low)<=max(Decimal('.000001'),max(abs(evidence.low),abs(claim.low))*Decimal('.00001')):return 'ambiguous'
 if evidence.negated:
  if evidence.low!=evidence.high or claim.low!=claim.high:return 'ambiguous'
  if claim.negated and evidence.low==claim.low:return 'supported'
  if not claim.negated and evidence.low==claim.low:return 'contradicted'
  return 'insufficient_evidence'
 if claim.negated:
  if claim.low!=claim.high:return 'ambiguous'
  if evidence.low==evidence.high==claim.low:return 'contradicted'
  if claim.low<evidence.low or claim.low>evidence.high:return 'supported'
  return 'ambiguous'
 disjoint=evidence.high<claim.low or evidence.low>claim.high or evidence.high==claim.low and (evidence.high_open or claim.low_open) or evidence.low==claim.high and (evidence.low_open or claim.high_open)
 if disjoint:return 'contradicted'
 subset=evidence.low>=claim.low and evidence.high<=claim.high
 if evidence.low==claim.low and claim.low_open and not evidence.low_open:subset=False
 if evidence.high==claim.high and claim.high_open and not evidence.high_open:subset=False
 return 'supported' if subset else 'ambiguous'
@dataclass
class Fact:
 subject:str
 attribute:str
 value:Value
 text:str
 start:int
 end:int
 period:str|None=None
 certain:bool=True
def facts(text):
 result=[]
 # Sentence boundaries preserve decimal points and commas in dates; only explicit predicates.
 for match in re.finditer(r'(?:(?:\.(?=\d))|[^.!?\n])+(?:\.(?!\d)|$)',text):
  sentence=match[0].strip();start=match.start()+len(match[0])-len(match[0].lstrip());sentence=sentence.rstrip('.')
  patterns=[(r'(.+?)\s+does not have\s+(.+)','negative_count'),(r'(.+?)\s+(?:has|have|contains|holds)\s+(?:exactly\s+)?(.+)','count'),(r"(.+?)(?:'s|’s)\s+(.+?)\s+(?:is|equals)\s+(.+)",'property'),(r'(.+?)\s+(?:is|measures)\s+(.+?)\s+(long|tall|wide|high|deep)','measure'),(r'(.+?)\s+(?:opened|was born)\s+(?:in|on)\s+(.+)','date'),(r'(.+?)\s+opens\s+at\s+(.+)','clock'),(r'(.+?)\s+costs\s+(.+)','cost')]
  for pattern,kind in patterns:
   m=re.fullmatch(pattern,sentence,re.I)
   if not m:continue
   subject=entity(m[1]);certain=bool(subject) and subject not in ['he','she','it','they','we','this','that'] and not re.search(r'\b(?:about|approximately|around|nearly|may|might|could|can|should|must|usually|sometimes|often|reportedly|according|estimates?|if|unless)\b',sentence,re.I)
   try:
    period=None
    if kind in ['count','negative_count']:
     body=m[2];body=re.split(r',\s*not\b',body,flags=re.I)[0];tm=re.search(r'\s+in\s+((?:19|20)\d{2})$',body)
     body=re.sub(r'^(?:about|approximately|around|nearly)\s+','',body,flags=re.I);body=re.sub(r'^no\s+','zero ',body,flags=re.I)
     if tm:period=tm[1];body=body[:tm.start()]
     vmatch=re.fullmatch(r'(?P<value>(?:(?:at least|at most|more than|less than|over|under)\s+)?'+NUMBER+r'(?:\s*(?:to|–|-)\s*'+NUMBER+r')?)\s+(?P<attribute>[A-Za-z][A-Za-z -]{0,40})',body,re.I)
     if not vmatch:break
     attribute=attr(vmatch['attribute']);value=parse_value(vmatch['value']);value.dimension='count:'+attribute;value.negated=kind=='negative_count'
    elif kind=='property':attribute=attr(m[2]);value=parse_value(m[3],attribute)
    elif kind=='measure':attribute=attr(m[3]);value=parse_value(re.sub(r'^(?:about|approximately|around|nearly)\s+','',m[2],flags=re.I))
    elif kind=='date':
     attribute='birth_date' if 'born' in sentence.lower() else 'opening_date'
     try:value=date_value(m[2])
     except ValueError:
      if re.fullmatch(r'\d{1,2}/\d{1,2}/\d{4}',m[2]):value=Value(Decimal(0),Decimal(0),'date');certain=False
      else:raise
    elif kind=='clock':attribute='opening_clock';value=time_value(m[2])
    else:attribute='price';value=parse_value(m[2])
    if re.search(r'\b(?:and|or|but)\b',attribute):certain=False
    result.append(Fact(subject,attribute,value,sentence,start,start+len(sentence),period,certain))
   except (ValueError,AssertionError,InvalidOperation):pass
   break
 return result
def verify(claim,evidence):
 cc=facts(claim);ee=facts(evidence)
 if not cc:return {'state':'not_applicable','high_confidence_contradiction':False,'comparisons':[],'reason':'No supported explicit entity/attribute/value frame; not a claim of correctness'}
 comparisons=[];states=[]
 for c in cc:
  aligned=[e for e in ee if e.subject==c.subject and e.attribute==c.attribute]
  if not c.certain:states.append('ambiguous');continue
  if not aligned:states.append('insufficient_evidence');continue
  valid=[e for e in aligned if e.certain and e.period==c.period]
  if not valid:states.append('ambiguous');continue
  outcomes=[relation(e.value,c.value) for e in valid]
  state='ambiguous' if len(set(outcomes))>1 else outcomes[0]
  states.append(state)
  for e,outcome in zip(valid,outcomes):comparisons.append({'subject':c.subject,'attribute':c.attribute,'period':c.period,'relationship':outcome,'claim_span':{'start':c.start,'end':c.end,'text':claim[c.start:c.end]},'evidence_span':{'start':e.start,'end':e.end,'text':evidence[e.start:e.end]}})
 state='ambiguous' if 'ambiguous' in states else 'contradicted' if 'contradicted' in states else 'supported' if all(x=='supported' for x in states) else 'insufficient_evidence'
 return {'state':state,'high_confidence_contradiction':state=='contradicted' and bool(comparisons) and len(cc)==1,'comparisons':comparisons,'reason':'Exact explicit entity, attribute, unit dimension and period alignment; all supplied evidence conflicts remain ambiguous'}

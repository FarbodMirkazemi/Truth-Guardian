"""Answer-only conservative extraction. No reference or annotation argument exists."""
import re
from common import *
from truth_guardian.text_utils import split_sentences
from truth_guardian.claim_extraction import non_checkable_reason
PRED=re.compile(r'\b(?:is|are|was|were|has|have|had|offers?|serves?|provides?|opens?|closes?|includes?|accepts?|can|will|does|do|costs?)\b',re.I)
CITATION=re.compile(r'^\(?\s*(?:passage|source|document)\s*\d+(?:\s*[,;&]\s*\d+)*\s*\)?[.]?$',re.I)
def extract(answer,sample_id):
    if not isinstance(answer,str):raise TypeError('answer must be text')
    units=[];last_subject=None
    for start,end in split_sentences(answer):
        text=answer[start:end];citation=CITATION.fullmatch(text.strip())
        if citation:
            if units:units[-1].setdefault('citation_spans',[]).append({'start':start,'end':end,'text':text})
            continue
        # Strip only a trailing citation marker, never the asserted clause.
        trailing=re.search(r'\s*\((?:Passage|Source|Document)\s+\d+\)\.?$',text,re.I)
        citations=[]
        if trailing:
            citations=[{'start':start+trailing.start(),'end':end,'text':answer[start+trailing.start():end]}];end=start+trailing.start();text=answer[start:end].rstrip();end=start+len(text)
        first=PRED.search(text);cuts=[];flags=[]
        negated=bool(re.search(r"\b(not|neither|nor|never|cannot)\b|n't",text,re.I))
        if first and not negated:
            for m in re.finditer(r',\s*(?:and\s+|but\s+)?|\s+(?:and|but)\s+',text):
                if m.start()<first.end():continue
                right=text[m.end():];pred=PRED.search(right)
                if pred and (pred.start()==0 or (re.match(r'[A-Z]|(?:the|a|an|it)\b',right) and len(right[:pred.start()].split())<=5)):
                    cuts.append((start+m.start(),start+m.end(),pred.start()==0))
        if negated:flags.append('negation_scope_preserved')
        prefix=None
        if first and first.start()>0:prefix=(start,start+first.start())
        a=start;shared=False;parts=[]
        for left,right,share in cuts:parts.append((a,left,shared));a=right;shared=share
        parts.append((a,end,shared))
        for a,b,shared in parts:
            while a<b and answer[a].isspace():a+=1
            while b>a and answer[b-1].isspace():b-=1
            if a==b:continue
            spans=[{'start':a,'end':b,'text':answer[a:b]}];claim=answer[a:b];local=list(flags)
            if shared and prefix:
                x,y=prefix
                while y>x and answer[y-1].isspace():y-=1
                spans.insert(0,{'start':x,'end':y,'text':answer[x:y]});claim=answer[x:y]+' '+claim
            pronoun=re.match(r'^(It|Its)\b',claim)
            if pronoun and last_subject and not shared:
                # Only simple singular inanimate antecedents; otherwise leave unresolved.
                x,y,subject=last_subject
                if re.search(r'\b(restaurant|cafe|business|hotel|bar|company|library)\b',subject,re.I):
                    rest_start=a+pronoun.end();rest=answer[rest_start:b]
                    spans=[{'start':x,'end':y,'text':subject},{'start':rest_start,'end':b,'text':rest}]
                    claim=subject+("'s" if pronoun.group()=='Its' else '')+rest;local.append('explicit_answer_antecedent_restored')
                else:local.append('unresolved_reference')
            elif re.match(r'^(He|She|They|This|That|Their|There)\b',claim):local.append('unresolved_reference')
            if not PRED.search(claim) and not re.match(r'^(Use|Place|Bend|Install|Remove|Add|Mix|Divide|Measure|Cut|Attach|Repeat|Press|Drill|Determine|Convert)\b',claim,re.I):local.append('fragment_or_unrecognized_predicate')
            if re.search(r'\b(and|or|but|while|including)\b',claim,re.I):local.append('possible_non_atomic')
            why=non_checkable_reason(claim,1)
            rec={'claim_id':f'{sample_id}_enh_c{len(units)}','sample_id':sample_id,'idx':len(units),'claim_text':claim,'normalized_text':' '.join(claim.split()),'contextualized_text':claim,'start':min(s['start'] for s in spans),'end':max(s['end'] for s in spans),'source_spans':spans,'citation_spans':citations,'is_checkable':not bool(why),'non_checkable_reason':why,'uncertainty':local,'verdict':None,'evidence':[],'confidence':None,'risk_score':None,'schema_version':'wp2.1-operational-1'}
            for s in spans:assert answer[s['start']:s['end']]==s['text']
            units.append(rec)
        if prefix:
            x,y=prefix
            while y>x and answer[y-1].isspace():y-=1
            subject=answer[x:y]
            if len(subject.split())<=12 and not re.match(r'^(It|Its|He|She|They|This|That)\b',subject):last_subject=(x,y,subject)
    return units

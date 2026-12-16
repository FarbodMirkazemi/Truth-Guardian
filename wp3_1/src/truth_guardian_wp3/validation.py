"""Strict numerical, identity and Unicode-offset contracts."""
from __future__ import annotations
import math,numbers
from typing import TypedDict,Any
class ValidationFailure(ValueError):
 def __init__(self,code,message):super().__init__(message);self.code=code
class Span(TypedDict):
 start:int
 end:int
 text:str
class AnalysisResult(TypedDict):
 schema_version:str
 request_id:str
 analysis_status:str
 decision:int|None
 raw_response_score:float|None
 calibrated_hallucination_probability:float|None
 claims:list[dict[str,Any]]
SC=tuple(x+'_score' for x in ('entailment','contradiction','neutral'))
STATUSES={'ok','over_budget','missing_evidence','invalid_hypothesis','processing_error','resource_failure','invalid'}
def number(x,name,lo=0.,hi=1.):
 if isinstance(x,bool) or not isinstance(x,numbers.Real) or not math.isfinite(float(x)) or not lo<=x<=hi:raise ValidationFailure('invalid_number',f'{name} must be finite within[{lo},{hi}]')
 return float(x)
def threshold(x):return number(x,'threshold')
def probability(row,tolerance=1e-5):
 try:v=[number(row[k],k) for k in SC]
 except KeyError as e:raise ValidationFailure('missing_probability',str(e))
 if abs(sum(v)-1)>tolerance:raise ValidationFailure('probability_simplex','Named probabilities do not sum to1 within tolerance1e-5')
 return v

def span(answer,s):
 if not isinstance(answer,str) or not isinstance(s,dict):raise ValidationFailure('invalid_span','Expected text and span object')
 a,b=s.get('start'),s.get('end')
 if isinstance(a,bool) or isinstance(b,bool) or not isinstance(a,numbers.Integral) or not isinstance(b,numbers.Integral) or not 0<=a<b<=len(answer) or answer[a:b]!=s.get('text'):raise ValidationFailure('invalid_span','Expected integer code-point offsets0<=start<end<=len(answer) and exact substring')
 return dict(start=int(a),end=int(b),text=s['text'],utf16_start=len(answer[:a].encode('utf-16-le'))//2,utf16_end=len(answer[:b].encode('utf-16-le'))//2)
def unique(rows,key):
 out={}
 for r in rows:
  k=r.get(key)
  if not isinstance(k,str) or not k or k in out:raise ValidationFailure('duplicate_or_missing_identity',str(k))
  out[k]=r
 return out

def decision(value,t):
 threshold(t)
 return None if value is None else int(number(value,'raw_response_score')>=t)
def config(c):
 expected={'version','name','models','weights','pool','quality','uncertain','threshold','comparison','formula','calibrator'}
 if set(c)!=expected:raise ValidationFailure('unsupported_configuration','Unexpected or missing method configuration fields')
 if c['version']!='wp3.1-policy-1' or c['comparison']!='>=' or c['formula']!='strongest_support_contradiction_v1' or c['pool'] not in ['mean','max','top3']:raise ValidationFailure('unsupported_configuration','Unsupported version/formula/pooling/comparator')
 if c['models'] not in [['enhanced_base'],['enhanced_large'],['enhanced_base','enhanced_large']]:raise ValidationFailure('unsupported_model_count','Only frozen enhanced Base/Large policies supported')
 if len(c['weights'])!=len(c['models']) or any(number(w,'weight')<=0 for w in c['weights']) or abs(sum(c['weights'])-1)>1e-12:raise ValidationFailure('unsupported_configuration','Positive weights must sum to1')
 if type(c['quality']) is not bool or type(c['uncertain']) is not bool:raise ValidationFailure('unsupported_configuration','Boolean strategy flags required')
 if c['calibrator'] not in [None,'artifacts/calibrator.v1.json']:raise ValidationFailure('unsupported_configuration','Unsupported calibrator artifact')
 import pathlib,json
 profiles=json.loads((pathlib.Path(__file__).resolve().parents[2]/'configs/protocol.v1.json').read_text(encoding='utf8'))['candidates']
 profile=next((x for x in profiles if x['name']==c['name']),None)
 if profile is None or any(c[k]!=profile[k] for k in ['models','weights','pool','quality','uncertain']):raise ValidationFailure('unsupported_configuration','Method declaration does not match executed strategy')
 threshold(c['threshold']);return c

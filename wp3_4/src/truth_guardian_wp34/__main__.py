import json,sys,argparse
from .runtime import analyze,analyze_candidate
p=argparse.ArgumentParser();p.add_argument('--candidate',action='store_true');a=p.parse_args();r=json.load(sys.stdin);allowed={'question','answer','reference_documents','config'}
if set(r)-allowed:raise ValueError('Unsupported request keys; annotations and cached scores never enter inference')
out=(analyze_candidate if a.candidate else analyze)(r.get('question',''),r.get('answer',''),r.get('reference_documents',''),r.get('config'));print(json.dumps(out,ensure_ascii=False,allow_nan=False))

import json,argparse,pathlib
from .runtime import analyze
p=argparse.ArgumentParser(description='Offline live Truth Guardian WP3.1 verification');p.add_argument('request');p.add_argument('--output');a=p.parse_args()
try:
 r=json.loads(pathlib.Path(a.request).read_text(encoding='utf-8-sig'))
 if set(r)-{'question','answer','reference_documents','config'}:raise ValueError('Unsupported request fields;labels/replay rows are forbidden')
 result=analyze(**r)
except (ValueError,TypeError) as e:result=analyze(None,None,[]);result['errors']=[{'code':'invalid_request_envelope','message':str(e)}];result['abstention_reasons']=['invalid_request_envelope']
s=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
if a.output:pathlib.Path(a.output).write_text(s,encoding='utf8')
else:print(s)

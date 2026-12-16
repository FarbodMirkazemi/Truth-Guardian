import json,pathlib,argparse
from .runtime import analyze
p=argparse.ArgumentParser(description='OfflineTruthGuardianWP3.2verification');p.add_argument('request');p.add_argument('--output');a=p.parse_args();r=json.loads(pathlib.Path(a.request).read_text(encoding='utf-8-sig'))
if set(r)-{'question','answer','reference_documents','config'}:raise ValueError('Unsupportedrequestkeys;labelsandstoredpredictionsforbidden')
s=json.dumps(analyze(**r),ensure_ascii=False,indent=2,allow_nan=False)
if a.output:pathlib.Path(a.output).write_text(s,encoding='utf8')
else:print(s)

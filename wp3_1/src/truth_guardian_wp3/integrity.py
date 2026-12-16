"""Portable artifact verification; trusted manifest is the release trust root."""
import pathlib,os,json,hashlib
from .validation import ValidationFailure
ROOT=pathlib.Path(__file__).resolve().parents[2]
def upstream():return pathlib.Path(os.environ.get('TRUTH_GUARDIAN_UPSTREAM',str(ROOT.parent/'wp3_handoff'))).resolve()
def read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig'))
def digest(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
_CACHE={}
def verify_file(p,expected):
 p=pathlib.Path(p)
 if not p.is_file():raise ValidationFailure('missing_artifact',str(p))
 stat=p.stat();key=(str(p.resolve()),stat.st_size,stat.st_mtime_ns,expected)
 if key not in _CACHE:
  if digest(p)!=expected:raise ValidationFailure('artifact_integrity',str(p))
  _CACHE[key]=True

def verify_runtime():
 p=ROOT/'configs/runtime_manifest.v1.json'
 if not p.exists():raise ValidationFailure('missing_artifact','Runtime manifest is required')
 m=read(p)
 for r in m['files']:verify_file((upstream() if r['root']=='upstream' else ROOT)/r['path'],r['sha256'])
 return m

def verify_models(models):
 assets=read(upstream()/'models/ASSETS.json');reg=read(upstream()/'MODEL_REGISTRY.json')['conditions']
 for key in {'encoder'}|{reg[m]['asset'] for m in models}:
  asset=assets[key]
  for name,sha in asset['files'].items():verify_file(upstream()/asset['path']/name,sha)
 return {m:reg[m] for m in models}

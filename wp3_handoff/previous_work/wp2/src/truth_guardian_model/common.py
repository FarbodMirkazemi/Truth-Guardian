import gzip,hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
WP1=ROOT.parent/'wp1'
def fingerprint(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def identity(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def records(path):
    with gzip.open(path,'rt',encoding='utf-8') if str(path).endswith('.gz') else Path(path).open(encoding='utf-8') as f:
        for line in f:yield json.loads(line)
def operational_records(split):
    """Use original validated WP1 exports locally, or the identical portable cohort in handoff."""
    path=WP1/f'data/exports/{split}.jsonl.gz'
    return records(path if path.exists() else ROOT/f'data/inputs/{split}.jsonl.gz')
def verify_wp1():
    m=read_json(ROOT/'manifests/wp1_reference.json')
    for rel,v in m['files'].items():
        if fingerprint(WP1/rel)!=v['sha256']:raise ValueError('WP1 changed: '+rel)
    return len(m['files'])

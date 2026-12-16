import os,sys,json,gzip,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ['USE_TF']='0';os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1';os.environ['HF_HOME']=str(ROOT/'runtime/huggingface')
sys.path[:0]=[str(ROOT/f'previous_work/{w}/src') for w in ['wp1','wp2','wp2_1']]
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)
def records(path):
    with gzip.open(path,'rt',encoding='utf8') if str(path).endswith('.gz') else Path(path).open(encoding='utf8') as f:
        for line in f:yield json.loads(line)
def jsonl(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(p,'wt',encoding='utf8') if str(p).endswith('.gz') else p.open('w',encoding='utf8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
def progress(stage,message):
    with (ROOT/'PROGRESS.md').open('a',encoding='utf8') as f:f.write(f'\n- {stage}: {message}\n')

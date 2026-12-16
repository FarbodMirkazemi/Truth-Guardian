import os,sys,json,hashlib,gzip
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];PROJECT=ROOT.parent
os.environ['USE_TF']='0';os.environ['HF_HOME']=str(ROOT/'.cache/huggingface');os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
sys.path[:0]=[str(PROJECT/'wp1/src'),str(PROJECT/'wp2/src')]
sys.path.extend([str(ROOT/'compat/wp1/src'),str(ROOT/'compat/wp2/src')])
def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(p)
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def records(path):
    with gzip.open(path,'rt',encoding='utf8') if str(path).endswith('.gz') else Path(path).open(encoding='utf8') as f:
        for line in f:yield json.loads(line)
def progress(milestone,experiment,result):
    p=ROOT/'progress.json';old=read(p) if p.exists() else {'completed_experiments':[]}
    old['current_milestone']=milestone;old.setdefault('completed_experiments',[]).append({'experiment':experiment,'result':str(result)});write(p,old)

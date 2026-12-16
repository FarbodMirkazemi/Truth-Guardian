"""Verified frozen dataset loading; historical membership is immutable."""
import hashlib, io, json, zipfile
from pathlib import Path
import pandas as pd
from .cleaning import clean_dataframe, parse_spans
from .config import Settings
ROOT=Path(__file__).resolve().parents[2]
def sha(data):return hashlib.sha256(data).hexdigest()
def validate_raw(df):
    required={'id','query','context','output','task_type','hallucination_labels'}
    if not required<=set(df.columns):raise ValueError('missing raw columns')
    if df.id.astype(str).duplicated().any():raise ValueError('duplicate sample ID')
    for row in df.to_dict('records'):
        if not all(isinstance(row[k],str) for k in ('query','context','output')):raise ValueError('text schema')
        if row['task_type'] not in ('QA','Summary','Data2txt'):raise ValueError('task type')
        if isinstance(row['hallucination_labels'],str):json.loads(row['hallucination_labels'])
        for s in parse_spans(row['hallucination_labels']):
            if not 0<=s['start']<s['end']<=len(row['output']) or row['output'][s['start']:s['end']]!=s['text']:raise ValueError('invalid original annotation offsets')
    return df

def load_frozen():
    z=zipfile.ZipFile(ROOT.parent/'team_deliverables/truth_guardian_p1.zip')
    originals=json.loads((ROOT/'manifests/original_artifacts.json').read_text())
    for rel,info in originals.items():
        p=ROOT.parent/rel
        with p.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=info['sha256']:raise ValueError('original artifact changed')
    manifest=json.loads((ROOT/'manifests/frozen_splits.json').read_text())
    raw={};clean={};logs={}
    external=zipfile.ZipFile(ROOT.parent/'datasets/RAGTruth-processed.zip')
    for s in ('train','test'):
        n=f'{s}-00000-of-00001.parquet';data=external.read(n)
        if data!=z.read('truth_guardian_p1/data/raw/'+n):raise ValueError('raw delivery mismatch')
        raw[s]=validate_raw(pd.read_parquet(io.BytesIO(data)))
        clean[s],logs[s]=clean_dataframe(raw[s],s,Settings())
    allclean=pd.concat(clean.values()).set_index('sample_id',drop=False)
    allraw=pd.concat(raw.values()).assign(id=lambda d:d.id.astype(str)).set_index('id',drop=False)
    frozen={};seen=set()
    for s,info in manifest['splits'].items():
        ids=info['sample_ids']
        if sha('\n'.join(ids).encode())!=info['sha256'] or len(ids)!=len(set(ids)) or seen&set(ids):raise ValueError('split manifest integrity')
        seen.update(ids);frozen[s]=allclean.loc[ids].reset_index(drop=True)
        stored=pd.read_parquet(io.BytesIO(z.read('truth_guardian_p1/'+manifest['historical_artifacts'][s]['member'])))
        if set(stored.sample_id.astype(str))!=set(ids):raise ValueError('historical membership changed')
    if seen!=set(allclean.index):raise ValueError('frozen population mismatch')
    for a,b in [('train','val'),('train','test'),('val','test')]:
        if set(frozen[a].context)&set(frozen[b].context):raise ValueError('exact context leakage')
    return frozen,allraw,logs

"""Lightweight source/relative-link/secret checks; no model imports or downloads."""
from pathlib import Path
import json,re,hashlib,sys
from urllib.parse import unquote
R=Path(__file__).resolve().parents[1]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def validate(root=R):
 problems=[];links=0;files=[]
 external={r['path'] for r in json.loads((root/'RUNTIME_ARTIFACT_MANIFEST.json').read_text())['files'] if not r['included_in_application_archive']}
 secret_patterns=[r'gh[pousr]_[A-Za-z0-9]{30,}',r'hf_[A-Za-z0-9]{30,}',r'AKIA[0-9A-Z]{16}',r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----']
 for p in root.rglob('*'):
  if not p.is_file():continue
  rel=p.relative_to(root)
  if any(k in rel.parts for k in ['node_modules','.next','runtime','__pycache__','.venv','.git']):continue
  if rel.as_posix() in external:continue
  files.append(p)
  if p.stat().st_size>=50*1024**2:problems.append(str(rel)+' oversized')
  if p.suffix.lower() in ['.safetensors','.pt','.joblib','.parquet','.whl']:problems.append(str(rel)+' forbidden resource')
  if p.name.startswith('.env') and p.name!='.env.example':problems.append(str(rel)+' environment secret file')
  if p.suffix in ['.md','.py','.js','.mjs','.cjs','.json','.csv','.yml','.yaml','.tex','.cff','.txt'] or p.name in ['.gitignore','.gitattributes']:
   s=p.read_text(encoding='utf-8-sig',errors='replace')
   if re.search(r'C:[/\\]Users[/\\](?!example)',s,re.I):problems.append(str(rel)+' personal path')
   if any(re.search(pat,s) for pat in secret_patterns):problems.append(str(rel)+' potential credential')
   if p.suffix=='.md':
    # Ignore code fences and literal inline-code examples when checking documentation links.
    md=re.sub(r'```[\s\S]*?```','',s);md=re.sub(r'`[^`]*`','',md)
    targets=re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',md)+re.findall(r'(?:src|href|srcset)="([^"]+)"',md)
    for raw in targets:
     target=raw.strip('<>').split('#')[0]
     if not target or re.match(r'[a-z]+:|^//',target):continue
     links+=1
     if not (p.parent/unquote(target)).is_file():problems.append(str(rel)+' broken link '+target)
 manifest=root/'manifests/SOURCE_SHA256.json'
 if manifest.exists():
  for row in json.loads(manifest.read_text())['files']:
   if sha(root/row['path'])!=row['sha256']:problems.append(row['path']+' source checksum mismatch')
 return {'files_scanned':len(files),'markdown_links_checked':links,'problems':problems,'external_resource_count':len(external),'hosted_ci_run':False}
if __name__=='__main__':
 result=validate();print(json.dumps(result,indent=2));sys.exit(bool(result['problems']))

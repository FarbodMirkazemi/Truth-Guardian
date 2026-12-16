"""Prepare required local assets explicitly; never fetch or substitute weights."""
import argparse,hashlib,json,os,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def safe(root,relative):
    target=(root/relative).resolve()
    if not target.is_relative_to(root.resolve()):raise ValueError('Asset path escapes its approved root')
    return target
def verify(root=ROOT):
    manifest=json.loads((root/'RUNTIME_ARTIFACT_MANIFEST.json').read_text(encoding='utf-8-sig'))
    missing=[]
    for row in manifest['files']:
        target=safe(root,row['path'])
        if not target.is_file() or target.stat().st_size!=row['bytes'] or sha(target)!=row['sha256']:missing.append(row['path'])
    return missing
def prepare(source,root=ROOT,copy=False):
    source=source.resolve();root=root.resolve()
    if source==root:raise ValueError('Supply a separate approved local asset directory')
    manifest=json.loads((root/'RUNTIME_ARTIFACT_MANIFEST.json').read_text(encoding='utf-8-sig'))
    linked=copied=0
    for row in manifest['files']:
        target=safe(root,row['path'])
        if target.is_file():
            if target.stat().st_size!=row['bytes'] or sha(target)!=row['sha256']:raise ValueError('Existing release file has an unexpected hash: '+row['path'])
            continue
        original=safe(source,row['path'])
        if not original.is_file() or original.stat().st_size!=row['bytes'] or sha(original)!=row['sha256']:raise ValueError('Approved source asset missing or hash mismatch: '+row['path'])
        target.parent.mkdir(parents=True,exist_ok=True)
        if copy:
            shutil.copyfile(original,target);copied+=1
        else:
            # Hard links share storage, not a path lookup. No original directory is
            # consulted at runtime. Never edit linked scientific artifacts.
            try:os.link(original,target);linked+=1
            except OSError:raise ValueError('Hard link unavailable; explicitly select --copy and ensure sufficient space') from None
    missing=verify(root)
    if missing:raise ValueError('Prepared release asset verification failed')
    return {'verified_files':len(manifest['files']),'hard_links_created':linked,'copies_created':copied}
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path);parser.add_argument('--copy',action='store_true');args=parser.parse_args()
    if args.source:print(json.dumps(prepare(args.source,copy=args.copy),indent=2))
    else:
        missing=verify()
        if missing:raise ValueError('Required assets unavailable; prepare the approved manifest files first: '+', '.join(missing[:5]))
        print('All required assets verified.')
if __name__=='__main__':main()

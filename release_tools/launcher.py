"""Portable owned-process launcher. Standard library only in the supervisor."""
import argparse,json,os,shutil,socket,subprocess,sys,time,urllib.request,urllib.error,uuid,webbrowser
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def check(root=ROOT):
    cfg=Path(sys.prefix)/'pyvenv.cfg'
    if not cfg.is_file() or 'include-system-site-packages = false' not in cfg.read_text(encoding='utf-8'):raise RuntimeError('Release environment must not inherit global packages.')
    if sys.prefix==sys.base_prefix:raise RuntimeError('Use the isolated release environment; follow installation instructions.')
    for rel in ['Truth-Guardian-Frontend/node_modules/next/dist/bin/next','Truth-Guardian-Frontend/.next/BUILD_ID','RUNTIME_ARTIFACT_MANIFEST.json','wp3_6/model_manifest.json','wp3_6/final_model_config.json']:
        if not (root/rel).is_file():raise RuntimeError('Required release file unavailable: '+rel)
    manifest=json.loads((root/'RUNTIME_ARTIFACT_MANIFEST.json').read_text(encoding='utf-8-sig'))
    for row in manifest['files']:
        target=(root/row['path']).resolve()
        if not target.is_relative_to(root.resolve()) or not target.is_file() or target.stat().st_size!=row['bytes']:raise RuntimeError('Required artifact missing or wrong size: '+row['path']+'; prepare approved assets.')
    if not shutil.which('node'):raise RuntimeError('Node.js is unavailable on PATH.')
    for port in [3000,8766]:
        with socket.socket() as sock:
            sock.settimeout(.3)
            if sock.connect_ex(('127.0.0.1',port))==0:raise RuntimeError(f'Port {port} is occupied. No existing process was changed.')
class Services:
    def __init__(self,device='cuda',deny_root=None):self.device=device;self.deny_root=deny_root;self.children=[];self.logs=[];self.stop_file=None;self.ready_seconds=None
    def start(self):
        check();runtime=ROOT/'runtime';runtime.mkdir(exist_ok=True);start=time.perf_counter()
        env=dict(os.environ,NEXT_TELEMETRY_DISABLED='1',USE_TF='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',PYTHONDONTWRITEBYTECODE='1',TG_ROOT=str(ROOT),TRUTH_GUARDIAN_UPSTREAM=str(ROOT/'wp3_handoff'))
        env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
        env['NODE_OPTIONS']='--require="'+(ROOT/'release_tools/offline-node.cjs').as_posix()+'"'
        flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        self.stop_file=runtime/(str(uuid.uuid4())+'.shutdown')
        try:
            self.logs=[open(runtime/(name+'.log'),'w',encoding='utf-8') for name in ['backend','frontend']]
            command=[sys.executable,'-I','-X','utf8','-X','faulthandler',str(ROOT/'release_tools/server.py'),'--device',self.device,'--stop-file',str(self.stop_file)]
            if self.deny_root:command+=['--deny-research-root',str(self.deny_root)]
            self.children.append(subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=self.logs[0],stderr=subprocess.STDOUT,creationflags=flags))
            self.children.append(subprocess.Popen([shutil.which('node'),str(ROOT/'Truth-Guardian-Frontend/node_modules/next/dist/bin/next'),'start','--hostname','127.0.0.1','--port','3000'],cwd=ROOT/'Truth-Guardian-Frontend',env=env,stdout=self.logs[1],stderr=subprocess.STDOUT,creationflags=flags))
            while time.perf_counter()-start<180:
                if any(c.poll() is not None for c in self.children):raise RuntimeError('A release service exited. Inspect local runtime diagnostics.')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:8766/api/v1/ready',timeout=3) as response:ready=json.load(response)
                    if ready['ready']:
                        with urllib.request.urlopen('http://127.0.0.1:3000',timeout=3) as response:
                            if response.status==200:self.ready_seconds=time.perf_counter()-start;return self
                except urllib.error.HTTPError as error:
                    try:
                        if json.load(error).get('state')=='failed':raise RuntimeError('Model initialization failed; check approved local assets/device.')
                    except (ValueError,KeyError):pass
                except (OSError,ValueError):pass
                time.sleep(.2)
            raise RuntimeError('Genuine readiness deadline expired.')
        except BaseException:self.stop();raise
    def stop(self):
        clean=True
        if self.children and self.children[0].poll() is None:
            self.stop_file.write_text('shutdown',encoding='utf-8')
            try:self.children[0].wait(timeout=135)
            except subprocess.TimeoutExpired:clean=False;print('Owned backend is still finishing native work; PID',self.children[0].pid,file=sys.stderr)
        if len(self.children)>1 and self.children[1].poll() is None:
            self.children[1].terminate()
            try:self.children[1].wait(timeout=10)
            except subprocess.TimeoutExpired:clean=False
        if self.children and self.children[0].poll() is not None and self.children[0].returncode!=0:clean=False
        if self.stop_file and clean:self.stop_file.unlink(missing_ok=True)
        for log in self.logs:log.close()
        return clean
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda','auto'],default='cuda');p.add_argument('--open',action='store_true');p.add_argument('--check-only',action='store_true');args=p.parse_args()
    if args.check_only:check();print('Release prerequisites and ports verified.');return
    services=Services(args.device)
    try:
        services.start();print(f'Ready: http://127.0.0.1:3000 ({args.device}); first analysis loads neural components. Enter q to stop.')
        if args.open:webbrowser.open('http://127.0.0.1:3000')
        while input().strip().lower()!='q':pass
    except (KeyboardInterrupt,EOFError):pass
    finally:services.stop()
if __name__=='__main__':
    try:main()
    except RuntimeError as error:print('Startup failed: '+str(error),file=sys.stderr);sys.exit(1)
    except OSError:print('Startup failed: required local dependency unavailable. Inspect local diagnostics.',file=sys.stderr);sys.exit(1)

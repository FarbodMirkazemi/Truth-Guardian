"""First-time setup, separate from normal startup. No global installation."""
import argparse,json,os,platform,subprocess,sys,venv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TORCH_URL='https://download-r2.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp312-cp312-win_amd64.whl#sha256=3313061c1fec4c7310cf47944e84513dcd27b6173b72a349bb7ca68d0ee6e9c0'
def run(command,**kwargs):
    result=subprocess.run(command,**kwargs)
    if result.returncode:raise RuntimeError('Setup step failed; no global packages were changed.')
def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--copy-assets',action='store_true');args=p.parse_args()
    if os.name!='nt' or sys.version_info[:2]!=(3,12) or platform.machine().lower() not in ['amd64','x86_64']:raise RuntimeError('Verified release requires Windows x64 and Python 3.12.')
    sys.path.insert(0,str(ROOT/'release_tools'))
    from assets import prepare
    print(json.dumps(prepare(args.assets,copy=args.copy_assets),indent=2))
    target=ROOT/'.venv'
    if not target.exists():venv.EnvBuilder(with_pip=True,system_site_packages=False).create(target)
    config=(target/'pyvenv.cfg').read_text(encoding='utf-8')
    if 'include-system-site-packages = false' not in config:raise RuntimeError('Release environment must not inherit global packages.')
    python=target/'Scripts/python.exe'
    run([str(python),'-I','-m','pip','install','--no-cache-dir','--no-deps',TORCH_URL])
    run([str(python),'-I','-m','pip','install','--no-cache-dir','-r',str(ROOT/'locks/requirements-common.lock')])
    run([str(python),'-I','-m','pip','check'])
    env=dict(os.environ,NEXT_TELEMETRY_DISABLED='1')
    frontend=ROOT/'Truth-Guardian-Frontend'
    # npm.cmd requires the Windows command processor; fixed command, no user interpolation.
    run(['cmd.exe','/d','/c','npm.cmd ci --no-audit --no-fund'],cwd=frontend,env=env)
    run(['cmd.exe','/d','/c','npm.cmd run build'],cwd=frontend,env=env)
    print('Setup complete. Start-TruthGuardian.ps1 performs no install or rebuild.')
if __name__=='__main__':
    try:main()
    except (RuntimeError,ValueError) as error:print(str(error),file=sys.stderr);sys.exit(1)
    except OSError:print('Required setup dependency is unavailable. See troubleshooting.',file=sys.stderr);sys.exit(1)

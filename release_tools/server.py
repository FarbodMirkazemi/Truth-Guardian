import argparse,json,os,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.update(USE_TF='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',TG_ROOT=str(ROOT),TRUTH_GUARDIAN_UPSTREAM=str(ROOT/'wp3_handoff'))
sys.path.insert(0,str(ROOT/'release_tools'))
from offline import install
parser=argparse.ArgumentParser();parser.add_argument('--device',choices=['cpu','cuda','auto'],default='cuda');parser.add_argument('--stop-file',required=True);parser.add_argument('--deny-research-root');args=parser.parse_args()
install(ROOT,args.deny_research_root)
sys.path.insert(0,str(ROOT/'wp4_1/src'))
# Import native modules before starting any control thread; never read stdin here.
import torch,uvicorn
from truth_guardian_service.app import create_app
from truth_guardian_service.settings import Settings
app=create_app(Settings(root=ROOT,device=args.device))
server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=8766,workers=1,access_log=False,log_level='warning'))
def control():
    while not Path(args.stop_file).exists():time.sleep(.1)
    server.should_exit=True
threading.Thread(target=control,daemon=True).start()
server.run();print(json.dumps({'shutdown_clean':getattr(app.state,'shutdown_clean',False)}),flush=True)

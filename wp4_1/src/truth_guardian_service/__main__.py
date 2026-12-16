import os
import logging
import argparse
os.environ.update(USE_TF='0', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
from .app import create_app
import uvicorn

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s')
    parser = argparse.ArgumentParser(description='Local Truth Guardian service (one inference worker)', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--port', type=int, default=8766, help='Loopback API port; Annotation Studio keeps 8765')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('port must be 1..65535')
    # One process only: multiple API processes would duplicate the full model.
    uvicorn.run(create_app(), host='127.0.0.1', port=args.port, workers=1, access_log=False)

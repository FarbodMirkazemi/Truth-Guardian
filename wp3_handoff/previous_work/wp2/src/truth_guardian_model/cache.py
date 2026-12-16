"""Content-addressed prediction caching, excluding all gold annotations."""
import json,sqlite3
from .common import identity
class PredictionCache:
    def __init__(self,path):
        path.parent.mkdir(parents=True,exist_ok=True);self.db=sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS predictions (key TEXT PRIMARY KEY,payload TEXT NOT NULL)')
    def infer(self,engine,pairs):
        outputs=[None]*len(pairs);missing={}
        for i,p in enumerate(pairs):
            key=identity([engine.identity,p['premise'],p['hypothesis']])
            row=self.db.execute('SELECT payload FROM predictions WHERE key=?',(key,)).fetchone()
            if row:outputs[i]={**p,**json.loads(row[0]),'cache_hit':True}
            else:missing.setdefault(key,[]).append((i,p))
        if missing:
            predictions=engine.infer([values[0][1] for values in missing.values()])
            for (key,values),prediction in zip(missing.items(),predictions):
                fields={k:v for k,v in prediction.items() if k not in values[0][1]}
                # Status/logits may be refreshed only by the same engine/input identity.
                self.db.execute('INSERT OR REPLACE INTO predictions VALUES (?,?)',(key,json.dumps(fields,allow_nan=False)))
                for i,p in values:outputs[i]={**p,**fields,'cache_hit':False}
            self.db.commit()
        return outputs
    def close(self):self.db.close()

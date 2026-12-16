from common import *
import torch
from truth_guardian_model.nli import NLIEngine
class AdaptedEngine(NLIEngine):
    def __init__(self,key='deberta',adapter=None,**kwargs):
        super().__init__(key,**kwargs)
        if adapter:
            path=Path(adapter);obj=torch.load(path,map_location='cpu',weights_only=True)
            assert obj['base_revision']==self.revision
            result=self.model.load_state_dict(obj['state_dict'],strict=False);assert not result.unexpected_keys
            self.identity=hashlib.sha256((self.identity+sha(path)).encode()).hexdigest()
            self.adapter_sha256=sha(path)
        self.model.eval()

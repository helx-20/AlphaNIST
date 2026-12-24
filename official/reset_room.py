"""Fresh reset capacity at the actual split ticks of the entropy-on reference."""
from pathlib import Path
import json,sys
import numpy as np
import torch


def gather(root):
    data=[]
    for rank in (72,73):
        path=root/f'control-{rank}.pt'
        a=torch.load(path,map_location='cpu',weights_only=False)
        assert a['seed']==rank and a['ticks']==160000 and a['mode']=='control'
        sm=a['draw_summary']
        reset=sm['resets'].numpy()
        assert reset.shape==(sm['total'],2)
        r=np.bincount(reset[:,0]//4096,minlength=160001)
        assert len(r)==160001 and r[0]==4096
        # The old last 1,000 updates turned off entropy. The next action at
        # tick 128,000 belongs to that segment and must not enter either count.
        data.append(r[:128000])
    x=np.stack(data)
    slots=x[:,8::8].ravel()
    cap=np.minimum(20,slots//2)
    n=x[:,1:].sum()
    return dict(ticks=len(slots),after_initial=int(n),used=int(cap.sum()),
                share=float(cap.sum()/n),leq39=int((slots<40).sum()),leq79=int((slots<80).sum()),
                quantiles=np.quantile(slots,[0,.01,.05,.25,.5,.75,.95,.99,1]).tolist(),
                mean=float(slots.mean()),hist=np.bincount(slots).tolist())


if __name__=='__main__':
    out=gather(Path(sys.argv[1])/'target20/search/SearchGrowplainS72U5000')
    print(json.dumps(out,indent=2,allow_nan=False))

"""Run on the same two training cards after release. Never changes the simulator or model."""
import json
import os
from pathlib import Path
import sys
import torch

from renew_plan import RULE
from renew_rank import FIT,CENTER,score
from fork_head import load_frozen
from state_risk import digest,load


def verify(root):
    assert torch.cuda.device_count()==2
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(2)
    source=Path(os.environ['CYCLE_FILE'])
    assert digest(source)==CENTER
    proof=[]
    for j in (0,1):
        dev=f'cuda:{j}'
        torch.cuda.set_device(j)
        f=root/f'pool-{74+j}.pt'
        data=load(f)
        params=load_frozen(os.environ['FORK_FILE'],FIT,dev)
        tables={k:{n:v.to(dev) for n,v in q.items()} for k,q in load(source)['tables'].items()}
        checks=[]
        for t,row in data['panels'].items():
            x,v,a,w=(row[k].to(dev) for k in ['x','value','age','weight'])
            y,p,pred=score(RULE,params,tables,x,v,a,w)
            for calc,stored in zip((y,p,pred),(data['scores'][t//8-1],row['p'],row['pred']),strict=True):
                assert torch.equal(calc.cpu(),stored),(j,t,float((calc.cpu()-stored).abs().max()))
            checks.append(t)
        assert checks and checks==sorted(checks)
        proof.append(dict(rule=RULE,seed=74+j,digest=digest(f),ticks=checks,tf32=True))
    return proof


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))

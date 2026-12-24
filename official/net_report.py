"""Reconstruct all eligible difference and ratio scores without using outcome labels."""
import json,sys,os
from pathlib import Path
import numpy as np
import torch
from fork_calibrate import predict
from cycle_price import RULES,CHECK,COST
from factor_report import review
from freeze_report import sha
from net_analysis import paired

CODE='14465e3b6b56a3c08dab079220b05ea2c2db86afc23b9996ccec0cc78f7f803d'


def price(root,centers,model,receipt,prior,pilot):
    path=Path(os.environ['FORK_PRICE']) if 'FORK_PRICE' in os.environ else Path(__file__).with_name('forkPrice76.json')
    assert sha(path)==CHECK
    x=json.loads(path.read_bytes())
    assert x['ratio']==COST and sha(prior)==x['base']
    mult=x['partitions']['combined']
    def score(weight,p):
        obs=np.c_[p[:,0].numpy()*np.square(weight.double().numpy()),p[:,1].numpy()]
        fit,_=predict(obs,mult)
        g,d=obs.T
        u,v=fit.T
        return torch.from_numpy(np.c_[g-COST*d,u-COST*v,u/np.maximum(v,8.),g/np.maximum(8.,d)])
    def support(y):
        obs=np.c_[y[:,7]*np.square(y[:,1]),y[:,8]]
        fit,n=predict(obs,mult)
        return np.c_[fit,n]
    result=review(root,centers,model,receipt,prior,pilot,rules=RULES,score=score,support=support,
                  code=CODE,version='fz14',prefix=7000,pricing=CHECK,infer=paired)
    for group in result['desc'].values():
        group['available_quota']=group.pop('per_group')
    return dict(result,calibration=CHECK,lambda0=COST)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==7 and sys.argv[6] in ('pilot','formal')
    r=price(*map(Path,sys.argv[1:6]),pilot=sys.argv[6]=='pilot')
    print(json.dumps(r,sort_keys=True,indent=1,allow_nan=False))

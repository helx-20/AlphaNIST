"""Cost-adjusted one-fork decisions with fixed predictions and fixed calibration."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import torch
from cycle_rule import FULL,MAX,REF,Allocation
from cycle_factor import FLAGS,Endpoints

RULES=('random','raw','calibrated','cal_ratio','ratio')
CHECK='d5cf225f13e9f940c26a443e09e258a1bc4f2865c598cab7ea78ca42759a677f'
COST=89.64052278119091


@lru_cache(maxsize=4)
def spec(device):
    source=os.environ.get('FORK_PRICE')
    raw=(Path(source) if source else Path(__file__).with_name('forkPrice76.json')).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==CHECK
    d=json.loads(raw)
    assert d['ratio']==COST and d['v']/d['c']==COST and d['cap']==MAX
    p=d['partitions']
    q=p['combined']
    assert q['n']==9857 and q['prior']==128
    a,b,c=[torch.tensor(v,device=device,dtype=torch.double) for v in (p['gain'],p['step'],q['scale'])]
    assert (len(a),len(b),c.shape)==(5,4,(30,2))
    assert c.isfinite().all() and (c>=0).all()
    return a,b,c


def columns(origin,pred):
    assert origin.shape==(FULL,) and pred.shape==(FULL,2)
    assert origin.device==pred.device and pred.dtype==torch.double
    torch._assert_async(((origin>0)&(origin<2.097)).all(),'invalid origin')
    torch._assert_async((torch.isfinite(pred)&(pred>0)).all(),'invalid fit')
    a,b,c=spec(pred.device)
    g=pred[:,0]*origin.double().square()
    d=pred[:,1].contiguous()
    j=torch.bucketize(g,a,right=True)*5+torch.bucketize(d,b,right=True)
    fit=c[j]
    u=g*fit[:,0]
    v=(d*fit[:,1]).clamp(1.,350.)
    return torch.stack((g-COST*d,u-COST*v,u/v.clamp_min(8.),g/d.clamp_min(8.)),1)


def select(order,alive,score,estimate):
    assert order.shape==alive.shape==estimate.shape==(FULL,)
    assert order.dtype==torch.long and alive.dtype==torch.bool
    assert score.shape==(FULL,len(RULES)-1) and score.dtype==torch.double
    torch._assert_async((order.sort().values==torch.arange(FULL,device=order.device)).all(),'order')
    torch._assert_async(torch.isfinite(score).all(),'nonfinite')
    pool=order[2*REF:]
    active=pool[alive[pool]]
    k=min(MAX,len(active))
    grid=score[active]
    ix=grid.argsort(dim=0,stable=True,descending=True)[:k]
    valid=grid.gather(0,ix)>0
    ids=torch.cat((active[:k,None],torch.where(valid,active[ix],-1)),1)
    src=ids[ids>=0].unique(sorted=True)
    use=(src[:,None,None]==ids[None]).any(1)
    dst=order[REF:REF+len(src)]
    assert k<=len(src)<=len(RULES)*k<=REF
    torch._assert_async((use.sum(0)[1:]==valid.sum(0)).all()&(use[:,0].sum()==k),'quota')
    return Allocation(src,dst,use,len(active),estimate[src])

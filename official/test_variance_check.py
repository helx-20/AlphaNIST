import numpy as np
import torch
from variance_order import FULL,FIRST,CLOCK,VarianceOrder
from stream_order import POP
from variance_check import VerifyVariance,sequence,validate_tapes
from variance_tape import export,WIDTH
from tempfile import TemporaryDirectory
from pathlib import Path


def fail(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('accepted inconsistent records')


def order():
    rng=np.random.default_rng(1715)
    sorter=VarianceOrder(torch.from_numpy(rng.permutation(FULL)),52112,1,8,source='new8')
    loc=sorter.pool.numpy()
    meter=VerifyVariance(None)
    cap=40
    quota=0
    totals=np.zeros(3,dtype=int)
    birth=np.zeros(FULL,dtype=np.int64)
    history=np.full((POP,3),-1)
    for t in range(8,384,8):
        birth[rng.choice(loc,size=int(rng.integers(22,310)),replace=False)]=t
        birth[t-birth>=350]=t
        scores=rng.integers(1,7,size=(FULL,3)).astype(float)
        scores[:,2]-=4
        age=t-birth
        pick=sorter.choose(t,torch.from_numpy(age),torch.from_numpy(scores))
        free=history!=birth[loc,None]
        z=dict(t=t,**sorter.diag)
        assert pick.k==min(cap,(age[loc]==0).sum()//2)
        mask=meter.choose(z,age[loc],free,scores[loc],pick.k)
        history=np.where(mask,birth[loc,None],history)
        assert pick.taken==mask.sum(0).tolist()
        np.testing.assert_array_equal(pick.source,loc[mask.any(1)])
        np.testing.assert_array_equal(pick.membership,mask[mask.any(1)])
        if t in CLOCK:
            quota+=pick.k
            totals+=np.asarray(pick.taken)
    meter.verify({'parts':torch.zeros(sorter.cursor,2,2)},quota,totals,sorter.finish())
    fail(lambda:meter.verify({'parts':torch.zeros(sorter.cursor,2,2)},quota+1,totals,sorter.cursor))


def tapes():
    ticks=[FIRST,FIRST+8,FIRST+16,FIRST+24]
    examples=[]
    for i,t in enumerate(ticks):
        x=torch.ones((1,2,8))
        examples.append(dict(t=t,ages=torch.tensor([3]),actions=x,dist=(x,x)))
    p=torch.tensor([0,0,3,3,3,3,3,3])
    t=torch.repeat_interleave(torch.tensor(ticks),2)
    n=p+1
    ref=dict(birth=torch.tensor([FIRST]),lane=torch.tensor([19]),steps=torch.tensor([2]))
    base=dict(keys=ref['birth']*FULL+ref['lane'],span=ref['steps'],rows=torch.ones(2,WIDTH))
    base['rows'][0,-3:-1]=0
    rows=torch.ones(int(n.sum()),WIDTH)
    for part,u,stamp in zip(rows.split(n.tolist()),p.tolist(),t.tolist(),strict=True):
        part[:,-3]=torch.arange(3-u,4)
        part[:,-2]=torch.arange(stamp-u,stamp+1)%32
    fork=dict(keys=torch.arange(8),age=torch.full_like(n,3),prefix=p,clock=t,span=n,rows=rows)
    f=dict(tapes=(base,fork),reference=ref,panels=examples,steps=torch.ones(4,2,dtype=torch.long))
    with TemporaryDirectory() as d:
        r=dict(export(d,1,0,f),union=4,index=1,rank=0)
        validate_tapes(Path(d),r,f)
        f['panels'][-1]['actions']=torch.zeros(1,2,8)
        fail(lambda:validate_tapes(Path(d),r,f))
        rows[-1,-2]+=1
        fail(lambda:sequence(fork,fork['age']-p,t-p))


if __name__=='__main__':
    torch.set_num_threads(1)
    order()
    tapes()
    print('VARIANCE_CHECK_OK')

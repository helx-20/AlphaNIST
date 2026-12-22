"""Fixed-source control, near ties, ineligible weights and lottery integrity."""
import torch

from light_split import LightAudit, plan, schedule
from protected_pool import PROTECTED, RETAINED, Protection, validate


def paired():
    assert [m in RETAINED for m in PROTECTED]==[False,True]
    assert all(schedule(m)==(8,50) for m in PROTECTED)
    g=torch.Generator().manual_seed(570)
    n=4096
    task=torch.arange(n)%5
    age=torch.arange(n)%100
    w=torch.ones(n)
    w[::7]=.5
    w[1::12]=.25
    w[3::10]=4/3
    raw=torch.rand(n,3,generator=g)
    raw[:202,1]=0.
    probs=raw.softmax(1)
    c=probs[:,1]
    rng=g.get_state()
    base=plan(task,age,w,c,g,quota=50)
    after=g.get_state()
    g.set_state(rng)
    ledger=Protection('protect')
    low=ledger.score(probs)
    new=plan(task,age,w,c,g,quota=50,low_score=low)
    assert torch.equal(g.get_state(),after)
    for key in ('src','owner','fan','drop'):
        assert torch.equal(getattr(base,key),getattr(new,key))
    assert (base.dst!=new.dst).any()
    for k in range(5):
        eligible=(task==k)&(age>0)&((w==1)|(w==.5))
        remaining=sorted(torch.where(eligible)[0].tolist(),key=lambda i:-float(c[i]))
        remaining=remaining[len(remaining)//50:]
        tickets=[i for i in reversed(remaining) if w[i]==1]
        expected=sorted(tickets,key=lambda j:float(c[j])+float(probs[j,2]))
        actual=torch.cat((new.dst[:,None],new.keep),1)[task[new.dst]==k].flatten()
        assert sorted(actual.tolist())==sorted(expected[:len(actual)])
    audit=LightAudit(n,'cpu','unused','protect')
    audit.protection=ledger
    audit.open(8,task,age,c,w,new,torch.arange(n))
    rows=torch.cat(audit.rows).numpy()
    data=ledger.data()
    out=validate('protect',rows,data,audit.dropped.numpy())
    assert sum(x['pool']['n'] for x in out['by_task'])==4*len(base.dst)
    data['low'][0,0]=torch.tensor([0.,.99999])
    try:
        validate('protect',rows,data,audit.dropped.numpy())
    except AssertionError:
        pass
    else:
        raise AssertionError('missed unordered ticket')


def near_tie():
    p=torch.zeros(400,3)
    p[:,1]=.125
    p[:,2]=.375
    p[0,1]=.5
    p[0,2]=.05
    p[27,2]=torch.nextafter(p[27,2],torch.tensor(0.))
    p[398,1]=torch.nextafter(p[398,1],torch.tensor(1.))
    p[:,0]=1-p[:,1:].sum(1)
    assert p[398,1:].sum()==p[397,1:].sum()
    low=Protection('protect').score(p)
    assert low[27]<low[397]<low[398]
    a=plan(torch.zeros(400,dtype=torch.long),torch.ones(400),torch.ones(400),
           p[:,1],torch.Generator().manual_seed(53),quota=50,low_score=low)
    assert a.src[0]==0 and a.src[1]==398
    assert 27 in torch.cat([a.dst,a.keep.flatten()])


if __name__=='__main__':
    from test_pool_replay import parity
    torch.set_num_threads(1)
    paired()
    near_tie()
    parity(True)
    print('PROTECTED_POOL_OK')

"""Causal releases, lost origins, duplicated paths and pending uniform variates."""
import numpy as np
import torch

from catalog_draw import Adaptive
from catalog_memory import calendar,correct,Prior,Ledger,HALF


def edge_case():
    # Three children of the same parent fail and one succeeds. A low-risk
    # source has been displaced and its survivors have weight 4/3.
    width=11
    events=Ledger((512,1024,1536),160,width,'cpu')
    born=torch.tensor([0,0,0,0,0,162,163,512,513,674,675])
    roots=born*width+torch.arange(width)
    roots[:4]=0
    slots=torch.tensor([0,0,0,0,2,3,4,5,6,7,8])
    lineage=torch.tensor([.25,.25,.25,.25,4/3,1.,1.,.5,.5,1.,1.])
    done=torch.tensor([True]*width)
    failed=torch.tensor([1,1,0,1,1,1,0,1,1,0,0]).bool()
    events.observe(roots,slots,lineage,done,failed)
    a,b,c=[events.at(j).long().numpy() for j in range(3)]
    assert a[0,:,0].tolist()==[12,9] and a[0,:,1].tolist()==[0,0]
    assert a[0,:,2].tolist()==[16,16] and a[0,:,3].tolist()==[12,12]
    assert not a[1].any() and not a[:,:,4:].any()
    assert b[1,:,4].tolist()==[12,0] and b[1,:,5].tolist()==[6,6]
    assert b[0,:,6].tolist()==[6,6] and b[0,:,7].tolist()==[12,0]
    assert b.sum()==48 and c[1,:,8].tolist()==[12,0]
    score=np.linspace(.001,.12,160)
    q0=.5/160+.5*score/score.sum()
    q1=q0[::-1]
    u=correct(a,q0)
    assert u[0,0]==1 and u[1,0]==.75 and u[0,1]==u[1,1]==0 and u[0,2]==u[1,2]==4/3
    v=correct(b,q1,q0)
    assert v[2,5]==.5/(160*q0[5]) and v[2,6]==.5/(160*q1[6])
    prior=Prior(score)
    z,_=prior.advance(512,a,q0)
    assert 0<=z.min()<=z.max()<=1
    prev=prior.seen.copy()
    z,s=prior.advance(1024,b,q1,q0)
    assert 0<=z.min()<=z.max()<=1
    np.testing.assert_allclose(prior.seen,prev*2**(-512/HALF)+v,rtol=0,atol=1.e-14)
    assert s['last_birth']==674


def history():
    g=np.random.default_rng(997)
    n,width=1024,256
    times=calendar(5000)
    assert len(times)==17 and times[:10]==tuple(range(3200,32001,3200)) and times[-1]==144000
    ledger=Ledger(times,n,width,'cpu')
    expected=np.zeros((len(times),2,2,n),dtype=np.int64)
    for i in range(120):
        t=g.integers(0,160001,size=width)
        r=t*width+g.integers(width,size=width)
        k=g.integers(n,size=width)
        mult=g.choice([3,6,12,16],size=width)
        done=g.random(width)<.9
        bad=(g.random(width)<.5)&done
        ledger.observe(torch.tensor(r),torch.tensor(k),torch.tensor(mult).float()/12,torch.tensor(done),torch.tensor(bad))
        for j in np.flatnonzero(done):
            for a,cut in enumerate(times):
                if t[j]<=cut-350:
                    b=int(a>0 and t[j]<=times[a-1])
                    expected[a,b,0,k[j]]+=mult[j]
                    expected[a,b,1,k[j]]+=bad[j]*mult[j]
                    break
    for j in range(len(times)):
        assert np.array_equal(ledger.at(j).numpy(),expected[j])


def draws():
    n=5000
    task=torch.arange(n)%5
    raw=torch.linspace(.001,.25,n,dtype=torch.float64)
    d=Adaptive(task,778,raw)
    g=torch.Generator().manual_seed(778)
    first=torch.rand(65536,dtype=torch.float64,generator=g)
    assert torch.equal(d.draw(400),torch.searchsorted(d.q.cumsum(0),first[:400],right=True))
    for j,t in enumerate((512,1024)):
        d.tick=t
        d.change(t,raw.flip(0) if not j else raw.square())
        assert torch.equal(d.draw(400),torch.searchsorted(d.tables[-1].cumsum(0),first[(j+1)*400:(j+2)*400],right=True))
    ix=torch.tensor([0,511,512,513,1024,1025])
    slots=torch.tensor([5,6,7,8,9,10])
    expected=torch.tensor([float(d.p[s]/d.tables[i][s]) for s,i in zip(slots,[0,0,0,1,1,2],strict=True)])
    assert torch.equal(d.mass(slots,ix*4096+71),expected)
    assert torch.equal(d.mass(slots,ix*4096+99),expected)
    flat=Adaptive(task,778,torch.ones_like(raw))
    assert torch.equal(flat.q,torch.full_like(raw,1./n))
    assert torch.equal(flat.draw(400),torch.searchsorted(flat.q.cumsum(0),first[:400],right=True))


if __name__=='__main__':
    torch.set_num_threads(2)
    edge_case()
    history()
    draws()
    print('CATALOG_MEMORY_OK 17 windows, identical draws, 4/3 survival, 0 deletion, 350 steps, original weights')

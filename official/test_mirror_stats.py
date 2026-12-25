"""Sanity checks independent of simulator, including non-identical stopping times."""
import numpy as np
import torch
from types import SimpleNamespace
from mirror_check import assignment,coupling,action
from mirror_stats import aggregate,vector,inference,metrics,status,values
from mirror_order import swap_bits
from stream_order import FIRST,END,ROOM


def rejects(fn,*args):
    try:
        fn(*args)
    except (ValueError,AssertionError,RuntimeError):
        return
    raise AssertionError('bad evidence admitted')


def selection():
    # Input ranks map to physical IDs, including a tied boundary, a previously selected
    # episode, an aged-out source and an ineligible newborn on a previously used lane.
    start=np.array([0,0,0,120,192,200,200,200,200])
    j=SimpleNamespace(pool=np.array([18,71,36,4,3,1,2,5,6]),start=start)
    j.at=lambda t,pool:np.arange(9)
    scores=np.ones((72,2))*10.
    scores[3,1]=14.
    last=np.full(9,-1)
    hit,n,tie,fresh,limit=assignment(j,200,scores,last,32)
    assert hit.tolist()==[3,4] and n==2 and not tie and fresh==4 and limit==2
    assert not len(assignment(j,200,scores,last,32)[0])
    j.start[:3]=190
    hit,n,tie,_,_=assignment(j,200,scores,last,32)
    assert n==3 and tie and hit.tolist()==[0,2]
    scores[71,1]=0.
    assert not len(assignment(j,200,scores,last,32)[0])
    for i in (21100,21200,21309):
        for r in (0,1):
            bit=np.random.default_rng(7700007+20*i+r).integers(0,2,ROOM//2,dtype=np.uint8)
            np.testing.assert_array_equal(bit,swap_bits(i,r))


def checks():
    n=4
    a=torch.arange(2*n*2*8).view(2*n,2,8).float()/12.
    mu=torch.ones_like(a)*.8
    sd=torch.ones_like(a)*.54
    a[::2,1]=-a[::2,0]
    a[1::2,0]=a[::2,0]
    z={'dist':(mu,sd),'actions':mu+sd*a}
    assert action(z,n)<1.e-5
    z['actions'][0,1,0]+=.01
    rejects(action,z,n)
    t=np.asarray([[1,2,3],[4,3,2],[5,4,3],[2,5,4]],np.int64)
    lanes=np.arange(3*n).reshape(n,3)
    m=torch.ones((16,8),dtype=torch.double)*8.
    m[[2,7,9]]*=-1
    d=dict(lanes=torch.from_numpy(lanes),log_prob=0.,moments=m,
           states=torch.randint(256,(END-FIRST,2,64),dtype=torch.uint8),
           paired=torch.tensor([1,3,4,2]),outcomes=torch.zeros(n,3,dtype=torch.long))
    coupling(d,t,lanes)
    rejects(coupling,dict(d,paired=d['paired']+1),t,lanes)
    rejects(coupling,dict(d,log_prob=.0001),t,lanes)
    rejects(coupling,dict(d,states=d['states']*0),t,lanes)
    rejects(coupling,d,t,lanes[:,[0,2,1]])
    m[8,0]+=1
    rejects(coupling,d,t,lanes)


def synthetic(g):
    n=32
    bands=g.normal(1.,4.,size=(n,3,4,2))
    t=g.integers(1,55,(n,3))
    m=np.ones((16,8))
    return dict(base=np.array([50,2300,2000,4000]),denominator=120,quota=n,steps=t,
                gain=bands.sum(2),task=g.integers(0,5,n),bands=bands,moments=m,
                outcome=g.integers(0,3,(n,3)),pred_err=0.,err=0.,rounding=0.)


def costs():
    rng=np.random.default_rng(9285)
    qs=[synthetic(rng) for _ in range(48)]
    q=qs[0]
    d=values(q)
    for j,((a,b,c),(x,y,z)) in enumerate(zip(q['steps'],q['gain'])):
        np.testing.assert_allclose(d[j],[[.5*(a+b),*x],[.25*(a+b+c+c),*(.5*(y+z))],[.5*(a+c),*y]])
    data=aggregate(qs)
    assert data['union']==48*32 and data['common']==sum(s['steps'][:,:2].min(1).sum() for s in qs)
    v=np.stack([vector(i) for i in qs]).reshape(3,16,14)
    base=v.sum((0,1))
    independent=base[8:11]/base[4]
    z=metrics(base)
    np.testing.assert_allclose(z[:,1],(46+independent[0])*(1-independent[1:]/[40,80])/46-1)
    np.testing.assert_allclose(z[:,2],z[:,0]-z[:,1])
    np.testing.assert_allclose(z[:,3],np.diff(np.array(data['total'])[[2,0]],axis=0)[0])
    np.testing.assert_allclose(np.sum(data['per_task'],0),data['total'])
    r=inference(v,512)
    assert r==inference(v,512) and r['family']==8 and r['critical']>1.5
    rejects(inference,np.repeat(np.ones_like(v[:,:1,:]),10,axis=1),512)
    rows=r['scales']
    for key in ('opposite','difference'):
        rows['raw'][key]['joint']=[-1.,-.01]
        rows['adam'][key]['joint']=[0.,.1]
    assert status(rows)
    rows['adam']['difference']['joint'][0]=1.e-9
    assert not status(rows)
    rows['adam']['difference']['joint'][0]=0.
    rows['raw']['opposite']['joint'][1]=0.
    assert not status(rows)


if __name__=='__main__':
    selection()
    checks()
    costs()
    print("mirrored nominations, paired costs, decomposition, eight intervals OK")

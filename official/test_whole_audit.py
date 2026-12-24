"""Reconstruct top sources and vacant destinations independently of the GPU allocator."""
import torch
import numpy as np
from whole_audit import form,verify_rank,ARMS,block,POLICY,NETS,LAW,RISK,PIN,CENTER,FIT
from renew_split import allocate


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('bad input accepted')


def check():
    torch.set_num_threads(2)
    rng=torch.Generator().manual_seed(807)
    n=4096
    cube=torch.randn(3,5,65537)
    x=cube.double().flatten(0,1)
    np.testing.assert_allclose(form(cube).reshape(15,15),(x@x.T).numpy(),atol=1.e-9)
    p=torch.rand(n,generator=rng,dtype=torch.float64)
    w=torch.rand(n,generator=rng)+.3
    a=1+torch.arange(n)%306
    a[:27]=0
    t=a%5
    l=torch.ones(n)
    l[68:78]=.5
    pr=torch.stack((p*(1-p),torch.rand(n,generator=rng)*300+1.),dim=1)
    for m in ARMS:
        y=pr[:,0]*w.double().square()
        if m!='weighted':
            y/=pr[:,1].clamp_min(8)
        plan,counts=allocate(t,a,l,y,rng,20,restricted=True)
        z=dict(t=8,src=plan.src,dst=plan.dst,choice=plan.drop,lineage=l,age=a,
               weight=w,prob=p,prediction=pr,score=y,task=t)
        row=[360,*counts]
        assert verify_rank(m,z,row,8).sum()==13
        reject(lambda:verify_rank(m,dict(z,score=y+.1),row,8))
        reject(lambda:verify_rank(m,dict(z,src=plan.src.flip(0)),row,8))
        reject(lambda:verify_rank(m,dict(z,dst=plan.dst.roll(1)),row,8))
    s=dict(occupied=[0]*32,carried=0,cost=[],mean=0.,sd=.5,raw_mean=0.,raw_sd=.5,
           changed=0,other_changed=0,first_steps=0)
    r=dict(index=6200,rank=0,seed=7700000+6200*20,arm='control',rule='control',actor=POLICY,table=LAW,
           center=CENTER,fit=FIT,risk=RISK,nets=NETS,warm=352,ages=[4096]+[0]*350,
           incoming=[0,0,4096,0],totals=[0,32,30,1],replay_max=0.,mass=32*4096,drawn=4096+384,
           starts=[[4096,4096]]+[[1,1]]*383,unused_final=1,copies=0,forks=0,audit=s,allocation=[],active=[],
           slots='a',first='b',rng='c',before='d',end='e')
    assert block(r,[],'control',6200,0)[1]['fresh']==32
    for k,v in dict(copies=1,actor=PIN,warm=384,unused_final=0,totals=[1,32,32,0]).items():
        reject(lambda:block(dict(r,**{k:v}),[],'control',6200,0))
    print('source order, renewal indices, incomplete paths, hashes and cost boundaries ok')


if __name__=='__main__':
    check()

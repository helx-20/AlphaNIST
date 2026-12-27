"""An independent, lane-keyed replay of all three proposal histories."""
import numpy as np
import torch
from variance_order import FULL,VarianceOrder,priorities,CHECK,CLOCK,LIMIT,FIRST,REF,ROOM
from focus_live import ordered


def histories():
    gen=np.random.default_rng(7781)
    order=gen.permutation(FULL)
    pool=np.sort(order[REF+ROOM:])
    stream=VarianceOrder(torch.from_numpy(order),52196,1,8,source='new8')
    birth=np.zeros(FULL,dtype=np.int64)
    used=[set() for _ in range(3)]
    total=0
    stats=[]
    for k,tick in enumerate(CHECK):
        rec=gen.permutation(pool)
        n=[0,1,11,80,219,3200,7,350,93,92,81][k%11]
        birth[rec[:n]]=tick
        # Most of the nominally eligible lanes are tied, all negative in one arm on some ticks.
        age=tick-birth
        assert age[pool].max()<=349
        zz=gen.integers(1,9,size=(FULL,3)).astype(float)
        zz[:,2]-=8 if k%3==0 else 6
        take=min(n//2,40)
        assert len(pool)==3328 and (age[pool]==0).sum()==n
        exp=np.zeros((FULL,3),dtype=bool)
        eligible=[]
        ties=[]
        for j in range(3):
            lanes=[i for i in pool if 8<=age[i]<=128 and (i,birth[i]) not in used[j]]
            eligible.append(len(lanes))
            top=sorted(lanes,key=lambda i:(-zz[i,j],i))
            ties.append(bool(0<take<len(lanes) and zz[top[take-1],j]==zz[top[take],j]))
            for i in top[:take]:
                if zz[i,j]>0:
                    exp[i,j]=True
                    used[j].add((i,birth[i]))
        e=stream.choose(tick,torch.from_numpy(age),torch.from_numpy(zz))
        mask=exp.any(1)
        assert e.k==take and e.fresh==n and e.tick==tick
        assert stream.diag==dict(eligible=eligible,ties=ties)
        assert e.taken==exp.sum(0).tolist()
        np.testing.assert_array_equal(e.source,np.flatnonzero(mask))
        np.testing.assert_array_equal(e.membership,exp[mask])
        np.testing.assert_array_equal(e.ages,age[mask])
        nadd=int(mask.sum()) if tick in CLOCK else 0
        np.testing.assert_array_equal(e.destination,order[REF+total:REF+total+nadd])
        total+=nadd
        stats.append([take,mask.sum(),*e.taken])
    assert CHECK==tuple(range(8,384,8)) and CLOCK==(352,360,368,376)
    assert 0<total==stream.finish()<=480 and LIMIT==40 and FIRST==352
    assert any(a>b and a==40 for a,_,_,_,b in stats)
    assert max(i-x for x,i,*_ in stats)>0


def value():
    p=torch.tensor([0.,.2,.49,.5,1.])
    b=torch.arange(5*44,dtype=torch.double).view(5,44)/1300.
    h=torch.tensor([1.,0.5,5.,1.e3,89.64052278119091*10],dtype=torch.double)
    d=torch.tensor([1.,350.,100.,5.,10.],dtype=torch.double)
    w=torch.tensor([.4,1.001,2.,.8,1.])
    z=priorities(p,(b*b).sum(1),h,d,w)
    y,x=ordered('riskmean',p,b)
    assert torch.equal(x,z[:,0]) and torch.equal(y,z[:,1])
    np.testing.assert_allclose(z[:,2],h.numpy()*w.numpy().astype(float)**2-89.64052278119091*d.numpy())
    assert z[-1,2]==0. and (z[:,2]<0.).any()
    for bad in (-1.e-12,1.001):
        try:
            priorities(torch.full_like(p,bad),(b*b).sum(1),h,d,w)
        except AssertionError:
            continue
        raise AssertionError('invalid probability')


if __name__=='__main__':
    torch.set_num_threads(1)
    histories()
    value()
    print('VARIANCE_ORDER_OK')

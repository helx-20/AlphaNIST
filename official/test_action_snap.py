"""Check all combinations against original training code including exact cutoff and first reset."""
import itertools
import numpy as np
import torch
from action_snap import schedule,signals,metrics,inspect,forecast,W
from action_signal import adjust


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('negative control passed')


def run():
    torch.set_num_threads(1)
    assert schedule(36)==[32,512] and schedule(4000)==[k*3200 for k in range(1,40)]
    reject(lambda:schedule(37))
    p=torch.linspace(0.,1.,W,dtype=torch.float64)
    score=1.+p*(1.-p)
    np.testing.assert_array_equal(forecast({'p':p},score),1.-p.float().numpy())
    reject(lambda:forecast({'p':p},score.roll(1)))
    tests=0
    for left in (8,16,24,32):
        ends=sorted(set([1,7,8,9,left-1,left,left+1,350]))
        grid=list(itertools.product(ends,ends,range(2),range(2)))
        n=len(grid)
        lanes=torch.arange(2*n).reshape(n,2)
        mark=torch.full((32,2*n),-1,dtype=torch.int8)
        u=torch.linspace(0.,1.,2*n,dtype=torch.float32)
        u[::9]=0.43
        u[1::9]=0.43
        expected=np.zeros((4,11))
        for i,(a,b,s,d) in enumerate(grid):
            for v,l,r in [(2*i,a,s),(2*i+1,b,d)]:
                if l<=left:
                    mark[32-left+l-1,v]=r
                    mark[32-left+l:,v]=1-r
            kind=0 if max(a,b)<=left else 3 if min(a,b)>left else 1 if (s if a<=left else d) else 2
            x=np.float32(s if a<=left else u[2*i].item())-np.float32(d if b<=left else u[2*i+1].item())
            x=float(x)
            y=s-d
            expected[kind]+=[1,y!=0,x*y>0,x*y<0,y!=0 and x*y==0,abs(x),x*x,x*y,(y==0)*x*x,
                             (x-y)**2,min(a,8)+min(b,8)]
        a,b,s,d=np.asarray(grid).T
        args=(left,a,b,s>0,d>0,*u[lanes].numpy().T)
        for bonus in (False,True):
            adv=torch.ones(32,2*n,1)
            row=adjust(adv,mark,u,32-left,lanes,bonus).numpy()
            k,x,y,r=inspect(*args,row,bonus)
            obs=np.array([metrics(x[k==v],y[k==v],r[k==v]) for v in range(4)])
            np.testing.assert_allclose(obs,expected,atol=1.e-10,rtol=0.)
            assert obs[0,9]==0 and obs[1:3,3].sum()==0
            for j in (0,1,2,3,4,5,6,7,8,9,12):
                bad=row.copy()
                bad[j]+=1
                reject(lambda:inspect(*args,bad,bonus))
            tests+=n
    print('snapshot endpoint and signed forecast checks',tests)


if __name__=='__main__':
    run()

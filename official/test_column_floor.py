"""Verify the lower envelope against complete integer enumeration and an explicit primal."""
from itertools import combinations
import numpy as np
from column_floor import bounds,design,lower_intervals,MODES


def exact(spec,p):
    a,h,lock,blocks=spec
    n=len(p)//4
    ok=[]
    for v in combinations(range(len(p)),n):
        x=np.zeros(len(p))
        x[list(v)]=1.
        if (x[lock]==1).all() and all(x[j].sum()==m for j,m in blocks) and (a@x<=h+1.e-11).all():
            y=p[x>0]
            ok.append((y.sum(),y.sum()-np.sqrt(y).sum()**2/n))
    return np.min(ok,axis=0)


def test():
    rng=np.random.default_rng(13700)
    for j in range(25):
        n=3 if j<20 else 4
        p=rng.exponential(size=4*n)**2
        if j==2:
            p[:]=.75
        if j==6:
            p[0]=0
        f=rng.integers(0,3,4*n)
        f[:2]=[1,0]
        if j==0:
            f[:]=0
        elif j==4:
            f[:]=1
        fw=rng.uniform(.1,1.,len(f))*f
        if j%2==0:
            fw=f.astype(float)
        w=rng.normal(size=(4*n,8))*.45
        w-=w.mean(0)
        start=rng.permutation(len(f))[:n]
        for mode in MODES:
            obj=design(start,f,fw,w,mode)
            value=exact(obj,p)
            low=bounds(p,obj)
            assert (low[:2]<=value+1.e-8*max(1.,p.sum())).all()
            assert low[1]<=low[2]+1.e-8*max(1.,p.sum())
            # Identically oriented rows attain the scalar deviation minimum for each set.
            row=np.repeat(np.sqrt(p[start,None]/4.),4,axis=1)
            np.testing.assert_allclose(np.square(row-row.mean()).sum(),
                                       p[start].sum()-np.sqrt(p[start]).sum()**2/n,atol=1.e-12)
    p=np.arange(20,dtype=float)**2
    for j in (1,2,8,64):
        got=bounds(p,design(np.arange(5),np.zeros(20,int),np.zeros(20),np.zeros((20,8)),'free'),j)
        assert 10.-5*(19/j)**2/4-1.e-4<=got[1]<=10
        np.testing.assert_allclose(got[0]+got[-1],30.,atol=1.e-8)
    t=np.linspace(0,5,100)
    a=np.minimum(3.*(t-.124)**2+.5,3.*(t-3.21)**2+1.)
    z,where=lower_intervals(a,t,3)
    assert abs(z-.5)<1.e-10 and abs(where-.124)<1.e-10
    print('100 enumeration tests, identical rows, grid bounds and exact interval minimum passed')


if __name__=='__main__':
    test()

from clean_shadow_stats import PAIRS,METHODS,N,compute,jack,joint
import numpy as np


def example(seed):
    rng=np.random.default_rng(seed)
    raw=rng.normal(size=(2,N,6,2,17))
    raw[0,:,1]=raw[0,:,0]
    raw[1,:,3]*=.3
    raw[1,:,3]+=1.25
    avg=raw.mean(3)
    g=np.einsum('aidk,ajfk->aidjf',avg,avg)
    w=((raw[:,:,:,0]-raw[:,:,:,1])**2).sum(-1)/2
    return raw,g,w


def slow(data):
    e,n,m,r,d=data.shape
    assert e==r==2 and m==6
    result=[]
    for a,b in PAIRS:
        x,y=data[:,:,a],data[:,:,b]
        def calc(t):
            u=(t[:,:,0]-t[:,:,1]).reshape(e,n,d)
            var=(u*u).sum(2).mean(1)/2
            avg=t.mean(2)
            total=((t*t).sum(3).mean((1,2))
                   -((avg.sum(1)**2).sum(1)-(avg*avg).sum((1,2)))/(n*(n-1)))
            return var,total
        wx,vx=calc(x)
        wy,vy=calc(y)
        delta=(x[1]-y[1]).mean(1)
        bias=sum(s@t for i,s in enumerate(delta) for j,t in enumerate(delta) if i!=j)/(n*(n-1))
        result.append([wx[0]/wy[0],vx[0]/vy[0],wx[1]/wy[1],vx[1]/vy[1],(vx[1]+bias)/vy[1]])
    return np.array(result)


def main():
    a=example(133)
    b=example(524)
    for data,g,w in (a,b):
        y,z=jack(g,w)
        f=slow(data)
        np.testing.assert_allclose(y,f,atol=1.e-12)
        assert f[2,3]<1 and f[2,4]>1
        arr=np.stack([slow(np.delete(data,i,axis=1)) for i in range(N)])
        np.testing.assert_allclose(z,(arr.mean(0)-arr)*np.sqrt((N-1)/N),atol=1.e-12)
    r=joint([a[1:],b[1:]])
    assert 1<r['critical']<5 and r['varying']==56
    assert len(r['results'])==12
    for name,row in r['results'].items():
        if 'fresh_' in name:
            assert row['grad_order']['se']==row['grad_total']['se']==0
        if 'mix_' in name:
            assert not row['passed']
    print('CLEAN_STATS',N,r['critical'],r['varying'])


if __name__=='__main__':
    main()

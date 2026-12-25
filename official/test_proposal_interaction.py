"""Small exact transport and independent resampling tests without a simulator."""
import numpy as np
from proposal_interaction import costs,contrast,inference,ledger,breakdown,NAMES


def rejects(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise RuntimeError('bad input accepted')


def main():
    q=np.array([.1,.2,.3,.4])
    p=np.full(4,.25)
    ids=np.repeat(np.arange(4),[1,2,3,4])
    steps=np.array([1,3,7,2])
    raw=np.array([2.,12.,5.,1.])
    y=np.stack([raw,raw**2],axis=1)
    slots=ids
    x=np.r_[10,steps[ids].sum(),y[ids].sum(0),20,np.tile([4.,2.,7.],4)]
    r=ledger(x,slots,steps[ids],y[ids],p/q)
    np.testing.assert_allclose(r[0],10*p@steps)
    np.testing.assert_allclose(r[1:3],10*((q*q/p)@y))
    assert abs(r[3]-10)<1.e-10
    rejects(ledger,x,ids,steps[ids]+1,y[ids],p/q)
    old=x.copy()
    old[1:4]=r[:3]
    left=old[None]
    right=np.r_[x,r][None]
    z,ok=contrast(left,right)
    assert ok.all() and z.shape==(1,12,2) and np.allclose(z[:,11],0.)
    np.testing.assert_allclose(z[0,0],z[0,10])
    rng=np.random.default_rng(3962)
    a=np.repeat(left,288,axis=0)
    b=np.repeat(right,288,axis=0)
    assert not inference(a,b,100)['defined']
    a[:,1:4]*=rng.uniform(.9,1.3,(288,3))
    b[:,1:4]*=rng.uniform(.8,1.1,(288,3))
    a[:,5:]*=rng.uniform(.8,1.1,(288,12))
    b[:,5:17]*=rng.uniform(.8,1.1,(288,12))
    result=inference(a,b,400)
    assert result['defined'] and result['family']==24 and result['invalid']==0
    assert list(result['rows'])==list(NAMES)
    vals=[]
    for group in (a,b):
        t=group.sum(0)
        c,v,w=t[1:4]/t[0]
        j0=c*np.array([v,w])
        costs0=[(c+d)*(np.array([v,w])-[r1,r2]) for d,r1,r2 in t[5:17].reshape(4,3)/t[4]]
        np.testing.assert_allclose(costs0,breakdown(t)['J'])
        vals.append((j0,np.array(costs0)))
    (l,z),(u,s)=vals
    f=b.sum(0)
    rv=f[17]*f[18:20]/(f[0]**2)
    manual=np.stack([u-l,s[2]-z[2],*(s-u),*((l-z)-(u-s)),u-rv,rv-l])/l
    np.testing.assert_allclose(manual,[[r[i]['value'] for i in ('raw','adam')] for r in result['rows'].values()],atol=1.e-12)
    e=inference(2*a,b*3,400)
    for name in result['rows']:
        for k in ('raw','adam'):
            np.testing.assert_allclose(result['rows'][name][k]['joint'],e['rows'][name][k]['joint'],atol=1.e-10)
    b[:,4]=0.
    assert not inference(a,b,50)['defined']
    rejects(inference,a[:200],b)
    print('exact transport, 24 contrasts, direction, unequal masses and invalid denominators passed')


if __name__=='__main__':
    main()

"""Exact enumeration with nonuniform target masses and both gradient scales."""
from pathlib import Path
import numpy as np
import torch
from fork_total import transport
from uniform_cost import totals,compare,review
from hermite_stats import old


def reject(f):
    try:
        f()
    except (AssertionError,ValueError):
        return
    raise AssertionError('bad input accepted')


def example():
    # Exact q distribution with ten draws, three nonuniform target masses.
    k=np.array([2,3,5])
    s=np.repeat(np.arange(3),k)
    p=np.array([.45,.15,.4])
    q=k/10.
    steps=np.array([10,75,220])
    v=np.array([[10.,400.],[9.,90.],[7.,100.]])
    packed=dict(slot=torch.from_numpy(s),steps=torch.from_numpy(steps[s]),
                values=torch.from_numpy((v*(p/q)[:,None]**2)[s]))
    y,lims=transport(packed,q)
    clean=3*((p[:,None]**2)*v).sum(0)
    np.testing.assert_allclose(y[:3]/10,np.r_[steps.mean(),clean],atol=1.e-12)
    assert abs(y[3]-10.)<1.e-12 and 0.<lims[0]<lims[1]<2.
    ref=packed['values'].numpy().sum(0)
    x=np.array([10,k@steps,*ref,30,600,3,90,350,6,15,245,8,37])
    z,details=totals(x[None,:],y[None,:])
    base=clean*steps.mean()
    for j,(cost,raw,adam) in enumerate(((0,0,0),(600,3,90),(350,6,15),(245,8,37))):
        expect=(k@steps/10.+cost/30.)*(ref/10.-np.array([raw,adam])/30.)
        np.testing.assert_allclose(z[0,:,j]+1.,expect/base)
    assert details['ess_fraction']<1.
    reject(lambda:totals(x[None,:],np.r_[y[:3],0.,1.][None,:]))
    reject(lambda:totals(x[None,:],np.r_[y[:3],10.,8.][None,:]))


def paired():
    rng=np.random.default_rng(145)
    z=rng.uniform(.01,.2,size=(288,38))
    z[:,:3]=rng.integers([200,12000,3500],[600,50000,3900],size=(288,3))
    z[:,3:6]=rng.integers(500,2500,size=(288,3))
    z[:,[6,10]]+=3.
    u=rng.uniform(0.85,1.15,size=(288,5))
    u[:,0]*=z[:,1]
    u[:,1:3]*=2.
    u[:,3]=z[:,0]
    u[:,4]=1.2*z[:,0]
    data=old(z)
    a=totals(data,u)[0]
    b=totals(z,u,0.)[0]
    np.testing.assert_allclose(a,b[:,:,:4])
    np.testing.assert_allclose(a,b[:,:,4:])
    compare(data,u,reps=250)
    c=compare(z[96:],u[96:],.5,reps=250)
    assert c['family']==16 and c['critical']>1.
    reject(lambda:compare(z[-180:],u[-180:],.5,reps=10))
    # One noisy gain estimate exceeds its independent reference in one block.
    extreme=z.copy()
    extreme[96,18]=2.*z[96,10]*z[96,2]/z[96,0]
    x=old(extreme)
    reject(lambda:totals(x,u))
    for b,v,alpha in [(x,u,None),(extreme[96:],u[96:],.5)]:
        result=compare(b,v,alpha,reps=250)
        full=totals(b.sum(0,keepdims=True),v.sum(0,keepdims=True),alpha)[0]
        measured=[r['value'] for r in result['scales']['adam'].values()]
        np.testing.assert_allclose(measured,full[0,1])
    # A negative remainder on the full sample is still a failure.
    x[:,7]=2.*x[:,3]*x[:,4]/x[:,0]
    reject(lambda:compare(x,u,reps=10))
    bad=u.copy()
    bad[2,0]=np.inf
    reject(lambda:compare(data,bad,reps=10))


if __name__=='__main__':
    example()
    paired()
    where=Path(__file__).resolve().parent
    if (where/'uniform94pilot.json').is_file():
        review(where,'pilot')
    print('OK uniform cost')

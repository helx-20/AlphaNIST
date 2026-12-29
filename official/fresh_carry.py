"""Exact propagation of the observed population still at risk, conditional on each task."""
import numpy as np
from fresh_incidence import reach,split

COLUMNS=('own','initial','prior_safety','prior_success','prior_timeout')
OUTCOMES=('success','safety','timeout')


def one(a,b):
    """Each row is an action count 1..T. Columns are successful, unsafe, timed out."""
    assert a.shape==b.shape and a.ndim==2 and a.shape[1]==3 and a.shape[0]>0
    x,y=reach(a),reach(b)
    if min(float(x.min()),float(y.min()))<=0:
        raise ValueError('conditional hazard undefined: no survivors on at least one side')
    mean=(x+y)*.5
    h=a/x[:,None]
    j=b/y[:,None]
    direct=(h-j)*mean[:,None]
    avg=(h+j)*.5
    cont=1-avg.sum(1)
    assert cont.min()>-1e-12 and cont.max()<=1.
    carry=np.zeros((len(a)+1,4))
    carry[0,0]=x[0]-y[0]
    fed=direct[:,[1,0,2]]
    for i in range(len(a)):
        carry[i+1]=carry[i]*cont[i]
        carry[i+1,1:]-=fed[i]
    np.testing.assert_allclose(carry.sum(1),np.r_[x-y,0.],rtol=1e-10,atol=2e-12)
    combined=np.concatenate([direct[:,:,None],avg[:,:,None]*carry[:-1,None,:]],axis=2)
    np.testing.assert_allclose(combined.sum(-1),a-b,rtol=1e-10,atol=2e-12)
    return combined,carry[:-1]


def explain(a,b):
    assert a.shape==b.shape and a.ndim==3 and a.shape[1:]==(350,3)
    assert not a[:,:-1,2].any() and not b[:,:-1,2].any()
    parts=[one(x,y) for x,y in zip(a,b,strict=True)]
    v=np.stack([p for p,_ in parts])
    c=np.stack([p for _,p in parts])
    late=v[:,32:,1,:].sum(axis=1)
    assert not c[:,:,3].any()
    assert not v[:,:,:,4].any()
    q=split(a,b)['action']
    assert q[2]==0
    np.testing.assert_allclose([late[:,1:].sum(),late[:,0].sum()],q[:2],atol=1e-11,rtol=1e-10)
    total=v[:,:,1:,:].sum((0,1,2))
    assert abs(total.sum()-(a[:,:,1:]-b[:,:,1:]).sum())<2e-11
    return v,c


def combined(v):
    # All five tasks have already been put on their original library masses.
    assert v.shape==(5,350,3,5)
    lines={'early':v[:,:32,1].sum((0,1)),'late':v[:,32:,1].sum((0,1)),
           'timeout':v[:,:,2].sum((0,1)),'all':v[:,:,1:].sum((0,1,2))}
    np.testing.assert_allclose(lines['all'],lines['early']+lines['late']+lines['timeout'],atol=1e-12)
    return lines


def origin(a,b,v):
    """Charge future late safety effects to the *earlier* time at which the histories differ."""
    assert a.shape==b.shape==(350,3) and v.shape==(350,3,5)
    x,y=reach(a),reach(b)
    if np.min([x,y])<=0:
        raise ValueError('origin needs both observed hazards')
    h=(a/x[:,None]+b/y[:,None])/2
    later=np.zeros(351)
    for t in range(349,-1,-1):
        later[t]=(1-h[t].sum())*later[t+1]+(h[t,1] if t>=32 else 0.)
    assert later.min()>=-1e-12 and later.max()<=1+1e-12
    q=-v[:,:,0]*later[1:,None]
    r=v[32:,1,:].sum(0)
    np.testing.assert_allclose(r[1],(x[0]-y[0])*later[0],atol=1e-11)
    np.testing.assert_allclose(r[[3,2,4]],q.sum(0),atol=1e-11)
    return q

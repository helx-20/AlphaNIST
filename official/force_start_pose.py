"""Decode the training catalog in assembly coordinates. Quaternion order is x,y,z,w."""
import numpy as np

TAGS=('start_random','start_assembled','start_near_assembled','start_pick','grasped_near_goal',
      'start_grasped','start_near_grasped')
TASKS=('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')
MESH=np.array([6,14,13,8,19])
# The target frame and held-end shift coincide for the five selected variants.
SHIFT=np.array([[-.0303,0,.005],[0,0,0],[0,0,0],[0,0,0],[0,0,.015]])
XY=.0025
TILT=.025


def matrix(x):
    assert x.ndim==2 and x.shape[1]==4
    norm=np.linalg.norm(x,axis=1)
    assert np.abs(norm-1.).max()<1.e-3
    a,b,c,d=(x/norm[:,None]).T
    return np.stack([1-2*b*b-2*c*c,2*(a*b-c*d),2*(a*c+b*d),
                     2*(a*b+c*d),1-2*a*a-2*c*c,2*(b*c-a*d),
                     2*(a*c-b*d),2*(b*c+a*d),1-2*a*a-2*b*b],axis=1).reshape(-1,3,3)


def xyz(state,cells):
    assert state.shape==(len(cells),72) and state.dtype.kind=='f'
    assert cells.dtype.kind in 'iu' and cells.min()>=0 and cells.max()<35
    assert np.isfinite(state).all()
    s=state.astype(float)
    task=cells%5
    for clock in (44,58):
        assert np.array_equal(s[:,clock],MESH[task])
    fix,held=(matrix(s[:,i:i+4]) for i in (48,62))
    assert np.bincount(task).shape==(5,)
    for i in range(5):
        assert np.ptp(s[task==i,47])<1.e-5
    local=s[:,59:62]-s[:,45:48]+np.einsum('nij,nj->ni',held-fix,SHIFT[task])
    rel=np.einsum('nji,nj->ni',fix,local)
    r=fix.swapaxes(1,2)@held
    roll=np.arctan2(r[:,2,1],r[:,2,2])
    pitch=np.arcsin(np.clip(-r[:,2,0],-1,1))
    return np.hypot(*rel[:,:2].T),rel[:,2],np.abs(roll)+np.abs(pitch)


FEATURES=('radius_mm','tilt_deg','height_mm')
SUMS=('complete','any_first','contact_first','contact_two_five','success')
RATES=('reach','contact_first','contact_two_five','success','pair')


def clock_counts(key,slot,completed,width,ends):
    assert key.ndim==1 and key.shape==slot.shape and key.dtype==np.int64
    assert np.array_equal(key[:width],np.arange(width)) and (slot>=0).all()
    close=ends(key,width)
    done=close>=0
    duration=close-key//width
    assert np.all(duration[done]>=1) and np.all(duration[done]<=350)
    np.testing.assert_array_equal(np.bincount(slot[done],minlength=len(completed)),completed)
    return np.bincount(slot[duration==1],minlength=len(completed))


def signal(z,d):
    n,fail,unsafe,contact,b,early,short=z[:,1:8].T
    assert (n>1).all() and (n>=d).all() and (d>=b).all()
    assert (short>=early).all() and (fail>=unsafe).all() and (unsafe>=contact).all() and (contact>=early).all()
    c=early-b
    s=n-fail
    assert (c>=0).all() and (c<=n-d).all() and (s>=0).all()
    sums=np.stack([n,d,b,c,s],axis=1)
    rates=np.stack([(n-d)/n,b/n,c/n,s/n,c*s/(n*(n-1))],axis=1)
    assert np.all((rates>=0)&(rates<=1))
    return sums,rates


def past(old):
    n=old[:,1]
    c=old[:,6]-old[:,5]
    assert np.all((n>1)&(c>=0)&(c<=n))
    # Strict comparisons on integers keep a boundary count in the lower bin.
    return np.sum(c[:,None]*100>n[:,None]*np.array([0,1,5,20]),axis=1)


def cuts(feature,idx):
    if len(idx)<40:
        return None
    low,high=np.quantile(feature[idx],[.25,.75])
    if high-low<.1:
        return None
    left=idx[feature[idx]<=low]
    right=idx[feature[idx]>=high]
    assert not np.intersect1d(left,right).size and min(len(left),len(right))>=len(idx)/4
    return left,right


def panels(cells,features,old,future):
    task=cells%5
    mass=.2/np.bincount(task)[task]
    assert abs(mass.sum()-1)<1.e-12 and len(future)==4
    code=5*cells+past(old)
    n,c,s=old[:,1],old[:,6]-old[:,5],old[:,1]-old[:,2]
    def pack(ix):
        result={}
        for age,(sums,rates) in future.items():
            total=sums[ix].sum(0)
            result[age]=dict(sums=total.tolist(),rates=rates[ix].mean(0).tolist())
        return dict(slots=len(ix),position=features[ix].mean(0).tolist(),
                    old=[float(y[ix].mean()) for y in (c/n,s/n,n)],endpoints=result)
    by_axis={}
    for j,k in enumerate(FEATURES):
        rows=[]
        for i in np.unique(code):
            ix=np.flatnonzero(code==i)
            tails=cuts(features[:,j],ix)
            if tails is None:
                continue
            a,b=tails
            rows.append(dict(task=int(i//5%5),tag=int(i//25),bin=int(i%5),mass=float(mass[ix].sum()),
                             n=len(ix),low=pack(a),high=pack(b)))
        by_axis[k]=rows
    return by_axis

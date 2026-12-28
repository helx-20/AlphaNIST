"""Whole-clip exchanges with a second-moment limit on failed weights and joint gradient matching."""
import numpy as np
from energy_select import control


def features(aux,t,f,fw,start):
    assert fw.shape==f.shape and np.isfinite(fw).all() and np.array_equal(fw>0,f>0)
    w=control(aux,t)
    origin=w[start].sum(0)
    cap=np.maximum(1.,abs(origin))
    w=w/cap
    initial=origin/cap
    lim=fw[start].sum()
    if lim>0:
        for v in (fw,fw**2):
            # Center every total on the particular original group, not the pool.
            w=np.column_stack((w,(v/v[start].sum()-1./len(start))*100))
        initial=np.r_[initial,0.,0.]
    np.testing.assert_allclose(w[start].sum(0),initial,atol=1.e-8)
    return w,initial


def proposals(free,weight,rng,k=12):
    """Candidate substitutes near in advantage second moment and uniformly in the free pool."""
    ix=free[np.argsort(weight[free],kind='stable')]
    center=np.searchsorted(weight[ix],weight,side='left')[:,None]
    spans=np.r_[np.full(k,16),np.full(k,256),np.full(k,1024)]
    nearby=ix[(center+rng.integers(-spans,spans+1,size=(len(weight),len(spans))))%len(ix)]
    return np.column_stack((nearby,free[rng.integers(0,len(free),size=(len(weight),k))]))


def multipliers(w,cost,f,start):
    import warnings
    from scipy.sparse import csr_matrix
    from scipy.optimize import linprog,OptimizeWarning
    assert not np.any(cost<0) and np.isfinite(cost).all() and np.mean(cost)>0
    # Preserve exact group counts, upper and lower bounds for the other moments.
    x=cost/np.mean(cost)
    a=csr_matrix(np.r_[w.T,-w.T])
    b=np.ones(2*w.shape[1])
    eq=(np.unique(f)[:,None]==f[None]).astype(np.float64)
    sizes=eq[:,start].sum(1)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options detected',OptimizeWarning)
        lp=linprog(x,A_ub=a,b_ub=b,A_eq=csr_matrix(eq),b_eq=sizes,bounds=(0.,1.),
                   method='highs-ds',options={'threads':1,'primal_feasibility_tolerance':1e-8})
    assert lp.success,lp.message
    lam=np.maximum(-lp.ineqlin.marginals,0)
    gain=(a.T@lam)*np.mean(cost)
    assert np.isfinite(gain).all()
    return gain


def select(gram,z,power,t,aux,fail,fw,starts,seed,*,loops,alpha,beta,reg,width):
    """Coordinate descent over 4 distinct subgroups, leaving source data in place."""
    assert alpha>0 and beta>=0 and reg>=0 and loops>0 and width>0
    assert len(z)%4==0 and starts.shape==(4,len(z)//4)
    assert np.array_equal(np.sort(starts.ravel()),np.arange(len(z)))
    assert len(z)==len(fail)==len(aux)==len(fw)
    assert np.all(power>=0) and np.isfinite(power).all() and np.all(fail<=t) and np.all(fw>=0)
    assert gram.shape==(len(z),len(z)) and np.all(np.isfinite(gram))
    assert fail.dtype.kind in 'iu' and np.min(fail)>=0
    rng=np.random.default_rng(seed)
    assert t>=1 and len(z)//4*t>4
    m=len(z)//4*t
    scale=1.-3/(m-1)
    avg=z.mean(0,dtype=np.float64)
    h=power-2*t*np.einsum('ij,j->i',z,avg,dtype=np.float64)+t*(avg@avg)
    assert np.all(h>=-1.e-6*(power+1.))
    cost=np.maximum(h,0)*(3*m/((m-1)*t*t))
    n=starts.shape[1]
    diag=gram.diagonal().astype(np.float64)
    assert np.min(diag)>=0
    controls=[features(aux,t,fail,fw,j) for j in starts]
    shifts=[multipliers(w,cost,fail,j) for (w,_),j in zip(controls,starts,strict=True)]
    active=np.zeros((4,len(z)),bool)
    active[np.arange(4)[:,None],starts]=True
    count=active.sum(0)
    swaps=np.zeros(4,int)
    energy=[]
    def scores():
        y=active.astype(np.float64)-.25
        r=y@forces.T
        shape=scale*alpha*np.trace(r)
        joint=scale*beta/4*r.sum()
        # Subtracting each original list’s shift is a constant.
        loss=cost@count+sum(shifts[j][act].sum()-shifts[j][starts[j]].sum() for j,act in enumerate(active))
        extra=reg*cost@((count-1)**2)
        return np.array((shape,joint,loss,extra,shape+joint+loss+extra))
    # forces[j,i] is the inner product of centered clip i and the residual sum in group j.
    forces=np.stack([np.einsum('ij,j->i',gram,m.astype(float)-.25,dtype=np.float64) for m in active])
    energy.append(scores())
    zero=fail==0
    for step in range(loops):
        for j in rng.permutation(4):
            act=active[j]
            w,ctrl=controls[j]
            adj=cost+shifts[j]
            free=np.flatnonzero(~act&zero)
            choices=proposals(free,w[:,2],rng,width) if len(free) else None
            other={k:np.flatnonzero((~act)&(fail==k)) for k in np.unique(fail) if k}
            other_sum=forces.sum(0)-forces[j]
            response=scale*(alpha*forces[j]+beta/4*(other_sum+forces[j]))
            factor=scale*(alpha+beta/4)
            inside=np.flatnonzero(act)
            priorities=adj[inside]+2*response[inside]+reg*cost[inside]*(2*count[inside]-3)
            order=inside[np.argsort(-priorities,kind='stable')]
            for a in order:
                if zero[a] and choices is None:
                    continue
                b=choices[a] if zero[a] else other[fail[a]]
                b=b[~act[b]]
                proposal=ctrl-w[a]+w[b]
                good=np.flatnonzero((np.abs(proposal)<=1.+1e-10).all(1))
                if not len(good):
                    continue
                b=b[good]
                gap=2*(response[b]-response[a])+factor*(diag[b]+diag[a]-2*gram[a,b])
                diff=gap+adj[b]-adj[a]
                if reg:
                    diff+=reg*(cost[b]*(2*count[b]-1)+cost[a]*(3-2*count[a]))
                k=int(np.argmin(diff))
                if diff[k]>=0:
                    continue
                h=b[k]
                change=gram[h].astype(np.float64)-gram[a]
                forces[j]+=change
                response+=factor*change
                ctrl[:]=proposal[good[k]]
                act[a]=False
                act[h]=True
                count[a]-=1
                count[h]+=1
                swaps[j]+=1
            np.testing.assert_allclose(ctrl,w[act].sum(0),atol=1.e-8)
            assert np.max(np.abs(ctrl))<=1.+1.e-8
        energy.append(scores())
        assert energy[-1][-1]<=energy[-2][-1]+1e-6*abs(energy[0][-1])+1e-7,(step,energy[-2:],alpha,beta)
    final_forces=np.stack([np.einsum('ij,j->i',gram,m.astype(float)-.25,dtype=np.float64) for m in active])
    np.testing.assert_allclose(forces,final_forces,rtol=1.e-8,atol=max(1.e-7,diag.max()*1.e-9))
    groups=[]
    stats=[]
    native=control(aux,t)
    for j,m in enumerate(active):
        start=starts[j]
        ids=rng.permutation(np.flatnonzero(m))
        groups.append(ids)
        assert len(ids)==n and np.array_equal(np.sort(fail[ids]),np.sort(fail[start]))
        before=[float(v[start].sum()) for v in (fw,fw**2)]
        after=[float(v[ids].sum()) for v in (fw,fw**2)]
        for a,b in zip(before,after,strict=True):
            assert abs(b-a)<=.01000001*a
        stats.append(dict(allowed=np.maximum(1.,np.abs(native[start].sum(0))).tolist(),
                          observed=native[ids].sum(0).tolist(),
                          before=before,after=after,swaps=int(swaps[j]),replaced=int((~m[start]).sum()),
                          original_energy=float(power[start].sum()),final_energy=float(power[ids].sum())))
    np.testing.assert_array_equal(count,active.sum(0))
    return np.stack(groups),dict(groups=stats,settings=dict(alpha=alpha,beta=beta,reg=reg,loops=loops,width=width),
                                trace=[d.tolist() for d in energy],multiplicity=np.bincount(count,minlength=5).tolist())

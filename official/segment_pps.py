"""Fixed-size inclusion weights on 32-step segments under common normalization."""
import json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.optimize import minimize

PIN='d279daa637150e6fc196096c0d2e1395696bb57d4937d5a1a49f1e2633ab33e5'
MODES=('uniform','failed','adv','weighted','exact','center','both','no_floor')
T=32


def proportional(x,lower=.125):
    assert x.ndim==1 and len(x)%4==0 and 0.<=lower<.25 and np.isfinite(x).all() and x.min()>0
    m=len(x)//4
    # Piecewise affine in the common multiplier.
    lo,hi=0.,1./np.partition(x,len(x)-m)[len(x)-m]
    for _ in range(54):
        b=(hi+lo)/2
        if np.clip(x*b,lower,1).sum()<m:
            lo=b
        else:
            hi=b
    y=np.clip(.5*(lo+hi)*x,lower,1)
    assert abs(y.mean()-.25)<5.e-13 and y.min()>0
    return y


def optimal(energy,aux):
    """Feasible solution and weak-duality certificate, with one or two moment constraints."""
    x=energy/energy.mean()
    n=len(x)
    f=aux-aux.mean(0)
    sd=f.std(0)
    assert (sd>0.).all() and np.isfinite(sd).all()
    f/=sd
    a=np.column_stack([np.ones(n),f])
    # Normalize the criterion by n in the optimizer. A negative price saturates at one.
    def parts(lam):
        cost=a@lam
        use=np.clip(np.sqrt(x/np.maximum(cost,x)),.125,1.)
        return use,cost
    def obj(lam):
        q,c=parts(lam)
        v=np.mean(x/q+c*(q-.25))
        return -v,(a.T@(.25-q))/n
    z=np.zeros(a.shape[1])
    z[0]=max(1.,(4*np.sqrt(x).mean())**2)
    res=minimize(obj,z,method='BFGS',jac=True,options={'gtol':1e-11,'maxiter':180})
    q,c=parts(res.x)
    # Restore linear equalities and then bounds by mixing toward the strict interior.
    y=q+a@np.linalg.solve(a.T@a,a.T@(.25-q))
    lo,hi=y.min(),y.max()
    w=min(1.,.125/max(.25-lo,.125),.75/max(hi-.25,.75))*(1-1.e-13)
    y=.25+(y-.25)*w
    assert .125<=y.min()<=y.max()<=1 and max(abs(a.T@(y-.25)/n))<1e-11
    bound=np.mean(x/q+c*(q-.25))/4
    ratio=np.mean(x/y)/4
    assert -1e-11<=ratio-bound<1e-5,(res.message,ratio,bound)
    return y,bound


def laws(e,aux,failed):
    w,s,t=aux[:,:3].T
    mu=s.mean()/T
    centered=t-2*mu*s+T*mu**2
    assert centered.min()>0 and (w>0).all() and e.min()>0
    signal=np.sqrt(centered)
    p=proportional(np.sqrt(e))
    assert 0<failed.mean()<1/7
    fail=np.where(failed,1.,(.25-failed.mean())/(1.-failed.mean()))
    q,low=optimal(e,s[:,None])
    r,bound=optimal(e,np.column_stack([s,centered]))
    return dict(uniform=np.ones(len(e))*.25,failed=fail,adv=proportional(signal),
                weighted=proportional(signal*w/T),exact=p,center=q,both=r,
                no_floor=proportional(np.sqrt(e),0.)),[low,bound]


def measure(e,aux,failed):
    n=len(e)
    w,s,t=aux[:,:3].T
    mu=s.mean()/T
    v=t.mean()/T-mu**2
    assert v>0
    qs,cert=laws(e,aux,failed)
    assert tuple(qs)==MODES
    table=[]
    for k,q in qs.items():
        assert abs(q.sum()-n/4)<1.e-8
        assert (k=='no_floor' or q.min()>=.125) and 0<q.min()<=q.max()<=1.
        gain=e/q/4
        np.testing.assert_allclose(q*(.25/q)*w,.25*w,rtol=1e-14)
        avg=q@s/(T*n/4)
        std=np.sqrt(q@t/(T*n/4)-avg**2)
        if k=='both':
            assert abs(avg-mu)<1.e-10*np.sqrt(v) and abs(std/np.sqrt(v)-1)<1e-10
        table.append([gain.sum(),gain[failed].sum(),q[failed].sum(),(avg-mu)/np.sqrt(v),
                      std/np.sqrt(v),(.25/q).max(),int((q>.99999999).sum()),int((q<.12500001).sum())])
    a=np.array(table)
    b=a[:,0]/e.sum()
    assert b[-1]<=b[4]+1e-10 and np.min(b[:4])>=b[4]-1e-10
    assert b[4]<=b[5]+1e-9 and b[5]<=b[6]+1e-5 and b[6]<1.00001
    return dict(energy=e.sum(),fail_energy=e[failed].sum(),fail_segments=int(failed.sum()),
                fields=table,dual=cert)


def one(path,stamp,idx,rank):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==stamp
    u=json.loads(raw)['measure']
    assert (u['index'],u['rank'],u['rows'])==(idx,rank,16384*T)
    z=u['audit']
    e=np.asarray(z['energy'],float)
    f=np.asarray(z['failures'])
    aux=np.asarray(z['aux'],float)
    assert np.array_equal(f>0,np.asarray(z['failed_weight'])>0)
    np.testing.assert_array_equal(aux[:,0],z['weight'])
    assert e.shape==f.shape==(16384,) and aux.shape==(16384,8)
    return dict(index=idx,rank=rank,**measure(e,aux,f>0))


def run(gram,folder):
    raw=gram.read_bytes()
    assert sha256(raw).hexdigest()==PIN
    a=json.loads(raw)
    assert folder.name==a['tag']=='Energy97Formalb' and len(a['rows'])==96
    rows=[]
    for i,v in enumerate(a['rows'],978000):
        assert v['index']==i and len(v['hashes'])==2
        for r,h in enumerate(v['hashes']):
            rows.append(one(folder/f'report-{i}-{r}.json',h,i,r))
    return dict(source=PIN,methods=MODES,rows=rows,columns=['energy','failed_power','failed_included',
                'mean_shift','sd_ratio','max_multiplier','saturated','at_or_below_floor'])


if __name__=='__main__':
    gram,folder,dest=map(Path,sys.argv[1:])
    a=run(gram,folder)
    with dest.open('x') as f:
        json.dump(a,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
    print(sha256(dest.read_bytes()).hexdigest())

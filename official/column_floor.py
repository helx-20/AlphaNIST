"""Bounds for whole-column selection. All powers use common, frozen normalization."""
from pathlib import Path
from hashlib import sha256
import json,sys,warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from scipy.sparse import csr_matrix
from energy_select import control

PIN='d279daa637150e6fc196096c0d2e1395696bb57d4937d5a1a49f1e2633ab33e5'
MODES=('free','mass','keep90','fixed')
N=4096
T=32
STEPS=64


def design(start,f,fw,w,mode):
    """As in E, keep each failure-count stratum and the original eight tolerances."""
    n=len(start)
    assert len(f)==len(fw)==len(w)==4*n and mode in MODES
    b=np.zeros(len(f),int)
    b[start]=1
    assert b.sum()==n
    keep=(b==1)&(f>0)
    cap=np.maximum(1.,np.abs(w[start].sum(0)))
    parts=[w.T,-w.T]
    limits=[cap,cap]
    if mode!='free' and keep.any():
        for p in (fw,fw**2):
            v=p/p[keep].sum()
            parts.extend([v,-v])
            limits.append([1.01,-.99])
    if mode=='keep90':
        parts.append(-keep.astype(float))
        limits.append([-int((9*keep.sum()+9)//10)])
    a=np.vstack(parts)
    h=np.concatenate(limits)
    assert np.all(a@b<=h+1.e-9)
    if mode=='fixed':
        locked=keep
        eligible=f==0
    else:
        locked=np.zeros_like(keep)
        eligible=~locked
    blocks=[]
    for j in np.unique(f[eligible]):
        layer=np.flatnonzero(eligible&(f==j))
        m=int(b[layer].sum())
        if m:
            blocks.append((layer,m))
    assert locked.sum()+sum(m for _,m in blocks)==n
    return a,h,locked,blocks


def lower_intervals(p,t,n):
    """Lower bound for nt² plus a concave function from lower bounds at the knots."""
    assert len(p)==len(t)>1 and t[0]==0. and np.all(np.diff(t)>0)
    linear=p-n*t*t
    slope=np.diff(linear)/np.diff(t)
    arg=np.clip(-slope/(2*n),t[:-1],t[1:])
    values=linear[:-1]+(arg-t[:-1])*slope+n*arg*arg
    i=int(np.argmin(values))
    return float(values[i]),float(arg[i])


def layers(blocks):
    """Only free variables with positive stratum counts are sent to the solver."""
    use=np.concatenate([ix for ix,_ in blocks])
    d=np.array([m for _,m in blocks])
    c=np.zeros((len(blocks),len(use)))
    start=0
    for j,(ix,_) in enumerate(blocks):
        c[j,start:start+len(ix)]=1.
        start+=len(ix)
    return use,csr_matrix(c),d


def bounds(power,design,steps=STEPS):
    a,h,lock,blocks=design
    n=lock.sum()+sum(m for _,m in blocks)
    assert n>0 and power.min()>=0 and np.isfinite(power).all()
    # Rescale to unit mean, returning to the original units at the end.
    unit=power.mean()
    e=power/unit
    x=np.sqrt(e)
    upper=np.partition(x,len(x)-n)[-n:].mean()
    grid=np.linspace(0,upper,steps+1)
    # Locked failures contribute fixed cost; feasibility is Ax <= h.
    locked_e=e[lock].sum()
    locked_x=x[lock].sum()
    if not blocks:
        z=locked_e-locked_x**2/n
        return np.asarray([locked_e,z,z,0.])*unit
    use,c,d=layers(blocks)
    aa=csr_matrix(a[:,use])
    hh=h-a[:,lock].sum(1)
    assert c.shape[0]==len(d)
    def solve(s):
        cost=e[use]-2*s*x[use]
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore','Unrecognized options detected',OptimizeWarning)
            v=linprog(cost,A_ub=aa,b_ub=hh,A_eq=c,b_eq=d,bounds=(0.,1.),
                      method='highs-ds',options={'threads':1,'primal_feasibility_tolerance':1.e-8})
        assert v.success,v.message
        assert np.max(aa@v.x-hh)<=2.e-7 and np.max(np.abs(c@v.x-d))<=2.e-7
        assert v.x.min()>=-1.e-7 and v.x.max()<=1+1.e-7
        lam=np.maximum(-v.ineqlin.marginals,0.)
        shift=a.T@lam
        # Any nonnegative multiplier gives a lower bound. Minimize by sorting per stratum.
        def certify(t):
            score=e+shift-2*t*x
            out=locked_e-2*t*locked_x-hh@lam
            for ix,m in blocks:
                values=score[ix]
                out+=np.partition(values,m-1)[:m].sum()
            return out+n*t*t
        val=locked_e-2*s*locked_x+v.fun+n*s*s
        assert abs(certify(s)-val)<1.e-5*max(1,n)
        actual=(locked_x+x[use]@v.x)/n
        opt=locked_e+e[use]@v.x-n*actual**2
        return np.array([certify(t) for t in grid]),opt
    # Every knot is a lower bound for the same feasible family, regardless of its multiplier.
    low,trial=solve(0.)
    z,where=lower_intervals(low,grid,n)
    other,b=solve(where)
    low=np.maximum(low,other)
    trial=min(trial,b)
    z,where=lower_intervals(low,grid,n)
    if trial-z>.01*n:
        other,b=solve(where)
        low=np.maximum(low,other)
        trial=min(trial,b)
        z,_=lower_intervals(low,grid,n)
    assert z<=trial+2.e-6*n and grid[-1]>=locked_x/n
    margin=1.e-7*n
    return np.asarray([max(0.,low[0]-margin),max(0.,z-margin),max(0.,trial),margin])*unit


def one(args):
    path,stamp,idx,rank=args
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==stamp
    u=json.loads(raw)['measure']
    assert (u['index'],u['rank'],u['rows'])==(idx,rank,N*4*T)
    z=u['audit']
    e=np.asarray(z['energy'])
    f=np.array(z['failures'])
    fw=np.array(z['failed_weight'])
    assert np.array_equal(fw>0,f>0)
    w=control(np.array(z['aux']),T)
    b,k=[np.asarray(z['orders'][v]) for v in ('balance','energy')]
    assert b.shape==k.shape==(4,N) and len(e)==N*4
    assert np.array_equal(np.sort(b.ravel()),np.arange(4*N))
    def parts(take):
        p=take[f[take]>0]
        return np.array([e[take].sum(),e[p].sum(),len(p),fw[p].sum(),fw[p]@fw[p]])
    measurements=[]
    for j,ix in enumerate(b):
        row=[]
        for mode in MODES:
            design_spec=design(ix,f,fw,w,mode)
            lo,dev,test,pad=bounds(e,design_spec)
            assert 0<=dev<=lo+1.e-5*e[ix].sum() and lo<=e[ix].sum()+1.e-5*e[ix].sum()
            assert dev<=e[ix].sum()-np.sqrt(e[ix]).sum()**2/N+1.e-5*e[ix].sum()
            if mode=='free':
                assert lo<=e[k[j]].sum()+1.e-5*e[ix].sum()
            row.append([lo,dev,test,pad])
        assert np.min(np.diff(np.array(row)[:,0]))>=-1.e-5*e[ix].sum()
        np.testing.assert_allclose(e[ix].sum(),u['selection']['groups'][j]['original_energy'])
        np.testing.assert_allclose(e[k[j]].sum(),u['selection']['groups'][j]['final_energy'])
        measurements.append(dict(b=parts(ix).tolist(),e=parts(k[j]).tolist(),bounds=row))
    return dict(index=idx,rank=rank,rows=measurements)


def collect(folder,gram):
    r=gram.read_bytes()
    assert sha256(r).hexdigest()==PIN
    obj=json.loads(r)
    assert obj['tag']=='Energy97Formalb' and len(obj['rows'])==96
    args=[]
    for i,d in enumerate(obj['rows'],978000):
        assert d['index']==i and len(d['hashes'])==2
        for rank,sig in enumerate(d['hashes']):
            args.append((folder/f'report-{i}-{rank}.json',sig,i,rank))
    with ProcessPoolExecutor(4) as work:
        data=list(work.map(one,args))
    return dict(modes=list(MODES),knots=STEPS+1,source=PIN,n=N,t=T,data=data)


if __name__=='__main__':
    print(json.dumps(collect(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False,separators=(',',':')))

"""Verify six methods, floors, exact inclusion under all offsets and HT estimation."""
from collections import Counter
from types import SimpleNamespace
import torch
from six_archive import Prefix,snapshot,install
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from six_select import schedule,sequence,choose,systematic,probabilities,ARMS,serial

items=[]
for g in (0,2,4,6):
    ix=list(schedule('formal',g)[2])
    assert len(ix)==48
    for j in range(len(ARMS)):
        assert Counter(sequence(i)[j] for i in ix)=={m:8 for m in ARMS}
    items+=ix
assert len(set(map(serial,items+list(schedule('pilot',0)[2]))))==194
rng=np.random.default_rng(113512)
for rep in range(44):
    n=24 if rep<36 else 16384
    a=rng.normal(size=(n,32))*np.exp(rng.normal(0,1.15,(n,1)))
    mx=rng.uniform(.6,2.1,n)
    w=(mx*rng.uniform(.35,1,n))
    z=np.column_stack([w*32,a.sum(1),(a*a).sum(1)])
    before=z.copy()
    x=w**2*((a-a.mean())**2).sum(1)
    p,cert=probabilities(z,mx)
    assert np.array_equal(z,before)
    for rank in range(2):
        sel,v,u=choose(items[rep],rank,p)
        if rank==0:
            j=v
        assert j==v-rank and all(len(np.unique(y))==n//4 for y in sel.values())
        assert all(np.array_equal(y,choose(items[rep],rank,p)[0][k]) for k,y in sel.items())
    assert np.array_equal(p['H'],(p['W']+p['M'])/2)
    assert abs(cert['share']['L']-min(.375,cert['share']['W']))<1e-9
    assert abs(cert['share']['U']-min(.5,cert['share']['W']))<1e-9
    if rep>=36:
        continue
    h=rng.normal(size=(n,7))
    for k,q in p.items():
        np.testing.assert_allclose(cert['predicted'][k],(x/q).sum()/x.sum()/4,rtol=1e-11)
        order=rng.permutation(n)
        end=np.unique(np.r_[0.,q[order].cumsum()[:-1]%1,1.])
        inc=np.zeros(n)
        total=np.zeros(7)
        power=0.
        for l,r in zip(end[:-1],end[1:],strict=True):
            if r-l<1e-12:
                continue
            ix=systematic(q,order,(l+r)/2)
            inc[ix]+=r-l
            total+=(r-l)*np.sum(h[ix]*(.25/q[ix,None]),0)
            power+=(r-l)*np.sum(x[ix]*(.25/q[ix])**2)
        np.testing.assert_allclose(inc,q,atol=5e-12)
        np.testing.assert_allclose(total,h.sum(0)/4,atol=1e-9)
        np.testing.assert_allclose(power,x@(1./q)/16,atol=1e-9)
    for k in ('W','M'):
        M=np.ones((1,n)) if k=='W' else np.vstack([np.ones(n),z[:,1:2].T/z[:,1:2].std(0)[:,None]])
        res=minimize(lambda y:np.sum(x/y)/x.sum()/4,np.full(n,.25),jac=lambda y:-x/y**2/x.sum()/4,
                     method='SLSQP',bounds=[(max(.125,v/11.16),1.) for v in mx],
                     constraints={'type':'eq','fun':lambda y:M@(y-.25),'jac':lambda y:M},
                     options={'maxiter':500,'ftol':1e-11})
        assert res.success and abs(res.fun-cert['predicted'][k])<1e-6

# Include a superseded slot with leftover storage and a pending owner's next vote.
def make(seed,prefix):
    return SimpleNamespace(bank=Prefix(4,10,'cpu',seed,prefix),cache=torch.zeros(10,3,90),calls=0)
x=make(37,0)
x.calls=1024
s=x.bank
s.next_free=4
s.clock[:4]=torch.tensor([350,7,12,11])
s.src[:4]=torch.tensor([1300,1400,1511,326])
s.lead[:4]=torch.tensor([2,4,8,4])
s.pointer[:4]=torch.tensor([2,0,3,1])
s.owner[0]=1
s.live[1]=s.src[0]
s.decides[1]=True
for i in range(4):
    j=int(s.pointer[i])
    x.cache[j,:,72]=i
    x.cache[j,:,73]=s.clock[i]-torch.tensor([2,4,8])
a=snapshot(x,x.calls)
v=[]
for seed in (333,334,335):
    new=make(seed,1024)
    install(new,a)
    b=new.bank
    assert (b.owner==4).all() and not b.decides.any() and (b.live==-1).all()
    assert b.next_free==3 and b.pointer[1]<0 and torch.equal(b.clock,s.clock)
    off,lead=b.pick(torch.arange(4),torch.arange(4))
    assert off[1]==0 and lead[1]==0 and b.available==3
    assert torch.all((off==0)|(off+lead==s.clock[:4]))
    v.append(b.next)
    new.cache.fill_(77.)
    b.lead.zero_()
assert not any(torch.equal(i,j) for k,i in enumerate(v) for j in v[k+1:])
broken=make(338,1024)
broken.bank.owner[1]=0
try:
    install(broken,a)
except AssertionError:
    pass
else:
    raise AssertionError('old live roles must not be restored')
print('six draws, 36 offset enumerations, 72 optima, 8 full-size pools and independent donor copies OK')

# A realistic saved feature file must identify every selected row, even after reloading.
from tempfile import TemporaryDirectory
from pathlib import Path
from hashlib import sha256
from six_gram import digest,validate_pool
from six_select import TABLE
from wpick_rollout import correction

with TemporaryDirectory() as root:
    folder=Path(root)
    i=items[3]
    r=1
    path=folder/f'features-{i}-{r}.pt'
    a=torch.from_numpy(rng.normal(size=(16384,32))*rng.lognormal(-3,1,(16384,1))).float()
    a[rng.random(a.shape)<.0003]-=1
    weight=torch.tensor(rng.uniform(.23,1.95,a.shape),dtype=torch.float32)
    failed=a<-.95
    z=torch.stack([weight.double().sum(1),a.double().sum(1),a.double().square().sum(1)],1).numpy()
    mx=weight.amax(1).double().numpy()
    p,meta=probabilities(z,mx)
    ids,seed,u=choose(i,r,p)
    inp=np.column_stack([z,mx,failed.sum(1).numpy(),*[p[k] for k in ARMS[1:]],
                         (weight.double()*failed).sum(1).numpy()])
    torch.save(torch.from_numpy(inp),path)
    d=digest(path)
    assert d==sha256(path.read_bytes()).hexdigest()
    cnt=int(failed.sum())
    shared=dict(index=i,rank=r,seed=97000000+20*i+r,table=TABLE,material=d,count=[0,cnt,0,cnt,0],
                initial=d,first_rng=d,resets=d,starts=4096+cnt,slots=4096)
    pool=dict(**shared,**meta,sequence=sequence(i),nsteps=480,features=d,selector=seed,offset=u,
              rows=16384*32,mass=float(weight.double().mean()),failed=cnt,mean=float(a.mean()),sd=float(a.std()+1.e-8))
    rows={}
    for k,q in p.items():
        y=ids[k]
        sel=failed[y].T
        raw=weight[y].T
        corrected=correction(raw,q,y)
        rows[k]=dict(**shared,ids=sha256(y.astype('<i8').tobytes()).hexdigest(),qmin=q.min(),qmax=q.max(),
            initial_mass=float(raw.double().sum()),before=float(raw[sel].double().sum()),
            after=float(corrected[sel].double().sum()),max_weight=float(corrected.max()),
            expected_fail=float(q@failed.sum(1).double().numpy()),gradient=dict(failure=int(sel.sum()),
                mass=float(corrected.double().sum()),mean=float(a[y].mean()),std=float(a[y].std())))
    raw=dict(pool=pool,rows=rows)
    assert validate_pool(folder,i,r,raw) is pool
    for k in ARMS:
        rows[k]['after']+=1.
        try:
            validate_pool(folder,i,r,raw)
        except AssertionError:
            pass
        else:
            raise AssertionError('altered corrected failure mass')
        rows[k]['after']-=1.
print('one complete synthetic feature file and six tamper checks OK')

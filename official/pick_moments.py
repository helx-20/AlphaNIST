"""What does preserving either of the two selection moments cost on the previous 96 paired pools?"""
from pathlib import Path
import hashlib,sys,io,json
import numpy as np
from pick_select import optimal,proportional,systematic,choose,serial

ARMS=('R','W','M','Q','C')


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def data(z):
    n=len(z)
    mass,s,t,mx=z[:,:4].T
    mu=s.mean()/32
    sq=t-2*mu*s+32*mu*mu
    assert np.all(sq>0)
    qmin=np.maximum(.125,mx/11.16)
    assert qmin.max()<.25
    return (mass/32)**2*sq,s,sq,qmin


def proposals(z):
    energy,s,sq,lower=data(z)
    one=np.full(len(z),.25)
    w=proportional(np.sqrt(energy),lower)
    mm,mu=optimal(energy,s[:,None],lower)
    qq,qu=optimal(energy,sq[:,None],lower)
    both,bu=optimal(energy,np.column_stack((s,sq)),lower)
    arms=dict(R=one,W=w,M=mm,Q=qq,C=both)
    bounds=dict(R=1.,W=objective(w,energy),M=mu,Q=qu,C=bu)
    for k,v in arms.items():
        assert v.shape==one.shape and np.all(v>=lower) and np.all(v<=1.)
        assert abs(v.mean()-.25)<1.e-11
        assert np.allclose(v*(1./(4*v)),.25,rtol=1.e-14,atol=1.e-14)
        assert -1.e-10<=objective(v,energy)-bounds[k]<2.e-5
        assert bounds['W']-2.e-5<=bounds[k]<=1.00001
    for k,p,x in (('M',mm,s),('Q',qq,sq),('C',both,s),('C',both,sq)):
        assert abs(np.dot(p-.25,x)/len(z))<1.e-10*max(x.std(),1.e-7)
        assert bounds[k]<=bu+2.e-5
    return arms,bounds


def objective(q,energy):
    return float(np.mean(energy/q)/(4*energy.mean()))


def draw(z,rec,i,r):
    assert z.shape==(16384,8) and z.dtype==np.float64
    probs,bounds=proposals(z)
    energy,s,sq,lo=data(z)
    _,_,t,mx,fail,w,c,_=z.T
    for k,pre in (('C',c),('W',w)):
        np.testing.assert_allclose(pre,probs[k],rtol=3.e-7,atol=3.e-7)
        probs[k]=pre
        np.testing.assert_allclose(objective(pre,energy),rec['predicted'][k],atol=1.e-9)
    from pick_select import SEED
    rng=np.random.default_rng(SEED+4*serial(i)+1+r)
    order=rng.permutation(len(z))
    u=float(rng.random())
    assert u==rec['offset']
    verify,_,_=choose(i,r,dict(P=probs['R'],R=probs['R'],W=probs['W'],C=probs['C']))
    n=len(z)*32
    full=s.mean()/32
    sd=np.sqrt(sq.sum()/(n-1))
    assert abs(sd-rec['sd'])<1.e-6
    rows={}
    for k,x in probs.items():
        sel=systematic(x,order,u)
        assert len(sel)==4096 and (mx/(4*x)).max()<2.8
        if k in verify:
            np.testing.assert_array_equal(sel,verify[k])
        m=s[sel].sum()/(n//4)
        y=np.sqrt((t[sel].sum()-m*m*(n//4))/(n//4-1))
        assert y>0
        cost=objective(x,energy)
        rows[k]=dict(cost=cost,gap=cost-bounds[k],share=float(x@sq/sq.sum()),
                     expected_shift=float((full-4*(x@s)/n)/sd),gain=float((sd+1e-8)/(y+1e-8)),
                     shift=float((full-m)/(y+1e-8)),sd=float(y/sd),
                     keep=float((x@fail)/fail.sum()),actual=float(fail[sel].sum()/fail.sum()),
                     corrected=float(((.25/x[sel])*sq[sel]).sum()/sq.sum()))
    return rows


def run(root):
    import torch,pick_select
    file=Path('pickGram116formal.json')
    assert digest(file)=='362fa2e49851f7a844110f2988d889831bb320cd1a98955ba762f13a3baebe43'
    pin=digest(Path(pick_select.__file__))
    assert pin=='d906858309f423f30d2f6d0538e438245cd68d265fdf3a19da49f44e66255edd'
    gram=json.loads(file.read_bytes())
    assert gram['tag']=='Pick116Formala' and len(gram['rows'])==96
    rows=[]
    for i,g in enumerate(gram['rows'],1161000):
        assert g['index']==i and len(g['pools'])==2
        for rank,meta in enumerate(g['pools']):
            p=root/'target20/search'/gram['tag']/f'features-{i}-{rank}.pt'
            raw=p.read_bytes()
            assert rank==meta['rank'] and hashlib.sha256(raw).hexdigest()==meta['features']
            f=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
            assert tuple(f.shape)==(16384,8) and f.dtype==torch.double and torch.isfinite(f).all()
            x=draw(f.numpy(),meta,i,rank)
            rows.append(dict(index=i,rank=rank,source=meta['features'],values=x))
    return dict(program=digest(Path(__file__)),selector=pin,gram=digest(file),arms=ARMS,rows=rows)


if __name__=='__main__':
    assert len(sys.argv)==2 and __debug__
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False,separators=(',',':')))

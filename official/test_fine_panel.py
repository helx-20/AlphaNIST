"""Independent direct cluster draws and re-reading the reference five-bank results."""
from fine_panel import *


def check():
    rng=np.random.default_rng(731)
    y=rng.integers(4,size=(5,5,4096,5))
    m=transitions(y)
    assert len(m)==3
    for key,(left,right) in PAIRS.items():
        a,b=(y[...,left]==0),(y[...,right]==0)
        assert m[key]['saved']==np.sum(~a & b) and m[key]['lost']==np.sum(a & ~b)
        assert m[key]['both']==np.sum(~a & ~b)
    slots=np.tile([0,0,1,1,1,2,3],(5,5,1))
    v=y[:,:,:7,:]==0
    for copies in (False,True):
        if copies:
            v[...,3]=v[...,4]
        z=estimate(v,slots,300)
        diff=np.stack([v[...,j].astype(float)-v[...,i] for i,j in ((1,3),(1,4),(4,3))],axis=-1)
        draws=np.zeros((300,3))
        r=np.random.default_rng(SEED)
        for i in range(5):
            for j in range(5):
                for b in range(300):
                    x=r.integers(0,4,4)
                    draws[b]+=np.concatenate([diff[i,j,slots[i,j]==t] for t in x]).mean(0)*4
        mu=diff.mean((0,1,2))*100
        sd=draws.std(0,ddof=1)
        ok=sd>1.e-11
        critical=np.quantile(np.max(np.abs((draws[:,ok]-mu[ok])/sd[ok]),axis=1),.95)
        assert abs(z['critical']-critical)<1.e-9
        for j,d in enumerate(z['items'].values()):
            assert abs(d['pp']-mu[j])<1.e-8 and abs(d['se']-sd[j])<1.e-8
            if ok[j]: assert np.allclose(d['joint'],mu[j]+np.array([-1,1])*sd[j]*critical)
            else: assert d['joint'] is None and d['direction']=='undefined'
    print('paired counts, direct draws, degenerate case verified')


if __name__=='__main__':
    check()
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        f=HERE/'quietCheck136.json'
        assert digest(f)==ORIGIN
        z=json.loads(f.read_bytes())
        assert [z['totals'][k]['success'] for k in ORDER[:3]]==[101833,102138,102093]
        for k in (FIVE,SIX):
            assert prior.make(root,k)==released(prior.metadata(k))
            assert z['evidence'][k]==digest(prior.metadata(k))
        for k in FACTORS:
            assert make(root,k)==released(metadata(k))
        print('four derived models verified')

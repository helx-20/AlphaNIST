"""Independent direct cluster draws and re-reading the reference five-bank results."""
from low_panel import *


def check():
    rng=np.random.default_rng(731)
    y=rng.integers(4,size=(5,5,4096,7))
    m=transitions(y)
    assert len(m)==21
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
        diff=np.stack([v[...,j].astype(float)-v[...,i] for i,j in [(i,j) for j in range(1,7) for i in range(j)]],axis=-1)
        draws=np.zeros((300,21))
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
    a=select(y)
    for b,fold in enumerate(a['folds']):
        other=(np.delete(y,b,axis=0)!=0).sum((0,2))
        assert fold['common']==min(range(7),key=lambda k:int(other[:,k].sum()))
        for i in range(5):
            k=fold['by_task'][i]
            assert k==min(range(7),key=lambda k:int(other[i,k]))
            assert fold['task_fail'][i]==np.count_nonzero(y[b,i,:,k])
        alt=y.copy()
        alt[b]=0
        alt[b,...,fold['common']]=3
        more=select(alt)['folds'][b]
        assert more['by_task']==fold['by_task'] and more['common']==fold['common']
    assert a['common_failure']==np.count_nonzero((y!=0).all(-1))
    z=select(np.zeros_like(y))
    assert z['oracle']==z['held_task']==z['held_common']==0 and z['task']==[0]*5
    assert all(r['by_task']==[0]*5 and r['common']==0 for r in z['folds'])
    print('paired counts, direct draws, identical outputs, holdout integrity verified')


if __name__=='__main__':
    check()
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        f=HERE/'fineCheck139.json'
        assert digest(f)==ORIGIN
        z=json.loads(f.read_bytes())
        assert [z['totals'][k]['success'] for k in ORDER[:3]]==[101833,102093,102138]
        for k in (FIVE,SIX):
            assert prior.make(root,k)==released(prior.metadata(k))
            assert z['evidence'][k]==digest(prior.metadata(k))
        for k in mid.FACTORS:
            assert mid.make(root,k)==released(mid.metadata(k))
            assert z['evidence'][k]==digest(mid.metadata(k))
        for k in FACTORS:
            assert make(root,k)==released(metadata(k))
        print('six derived models verified')

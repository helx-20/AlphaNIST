"""Replay the proposal-age comparison on identical parameter paths, separately from timing."""
from pathlib import Path
from statistics import median
import json,torch,sys
from norm_review import sha,load
from norm_bind import VERSIONS

INTERVAL=(1,2,4,5,10,20)
FLOOR=(.02,.05,.1,.2)


def probe(home):
    proof={}
    rows=[]; times=[]
    for v in ('fnha','fnhb','fnhc','fcha','ffhb'):
        tag=f'CleanRows{v}GrowplainS96U8'
        work=home/'work/NIST-official'
        job=home/'work/jobs'/tag
        log=work/(tag+'.log')
        out=work/(tag+'.out')
        assert out.read_text().splitlines()[-1]=='DONE'
        assert (job/'code.commit').read_text().strip()==VERSIONS[v]
        lines=log.read_text().splitlines()
        assert len([s for s in lines if s.startswith('VERIFIED ') and 'model_113008.pt 256 ' in s])==1
        stamp=[float(s.strip().split()[2][:-1]) for s in lines if s.strip().startswith('Iteration time:')]
        assert len(stamp)==8
        proof[v]=dict(version=VERSIONS[v],log=sha(log),out=sha(out),elapsed=stamp,steady_median=median(stamp[1:]),files={})
        for i in (96,97):
            f=home/'training/target20/search'/tag/f'global-{i}.pt'
            d=load(f)
            proof[v]['files'][str(i)]=sha(f)
            assert d['tick']==256 and d['ranks']==2 and d['stats'].shape==(8,16)
            assert torch.isfinite(d['stats']).all() and d['stats'][:,12].max()<1.e-6
            if v=='fnha':
                assert len(d['probe'])==8
                for j,(r,t) in enumerate(d['probe']):
                    assert r.shape==(20,50) and len(t)==20 and torch.isfinite(r).all()
                    rows.append(r)
                    if j:times.extend(t)
    data=torch.stack(rows)
    uniform=data[:,:,0].sum()
    ideal=data[:,:,1].sum()
    pairs=data[:,:,2:].reshape(len(rows),20,len(FLOOR),len(INTERVAL),2)
    results=[]
    for k,eps in enumerate(FLOOR):
        hist=pairs[:,:,k,:,0]
        fresh=hist[:,:,0]
        tv=pairs[:,:,k,:,1]
        assert (fresh>=data[:,:,1]*(1-1.e-10)).all()
        assert (tv>=0).all() and (tv<=1).all()
        for j,age in enumerate(INTERVAL):
            val=hist[:,:,j]
            other=tv[:,:,j]
            assert torch.equal(fresh[:,::age],val[:,::age]) and not other[:,::age].any()
            f=val.sum(1)/data[:,:,0].sum(1)
            results.append(dict(floor=eps,interval=age,ratio=float(val.sum()/uniform),
                   excess=float(val.sum()/fresh.sum()-1),worst=float(f.max()),median=float(f.median()),
                   worse_pools=int((f>1).sum()),mean_tv=float(other.mean()),
                   per_stage=[float(val[:,h].sum()/data[:,h,0].sum()) for h in range(20)]))
    return dict(pilots=proof,mean_moment=float(data[:,:,0].mean())/(4096*32)**2,
                best=float(ideal/uniform),panels=len(rows),steps=int(data.shape[1]),
                refresh_ms=median(times)*1000,comparison=results)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(probe(Path(sys.argv[1])),sort_keys=True,allow_nan=False))

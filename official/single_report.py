"""Conditional split diagnostic. No gradients or per-path records in the public output."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from freeze_report import POLICY,NETS,LAW,RISK,sha

VER='fz4'
CODE='fae081d034fcc94076b6e3f692c0fa39b3c16a2f3d7194e2cb840506eedfa51c'
METHODS=('current','weighted')
REPS=10000
SEED=765004
KEYS=('age','task','weight','softtime','p','critic','safety','weighted')
TIMES=(0,8,16,24)


def record(r,arm,i,rank,pilot):
    assert r['index']==i and r['rank']==rank and r['arm']==arm and 0<=rank<=1
    assert r['seed']==7700000+i*20+rank and r['warm']==352
    assert r['actor']==POLICY and r['table']==LAW and r['risk']==RISK and r['nets']==NETS
    assert r['incoming']==[0,0,4096,0] and r['totals'][0]==0 and r['totals'][1]>0
    assert sum(r['ages'])==4096 and r['ages'][-1]==0 and r['drawn']>4096
    c=r['local_cost']
    t=TIMES[i%4]
    assert c['at']==t and tuple(c['labels'])==KEYS
    assert 0<=r['replay_max']==max(c['relative_error'])<.001
    ns,nc=r['forks'],r['copies']
    assert r['active']==[[t,ns,nc]] and 0<ns<=81 and ns<=nc<=ns+40
    assert (nc==ns)==(arm=='weighted')
    if pilot:
        p=c['probe']
        assert p['paths']==ns+4*nc and p['full_gap']==0 and 0<=p['full_relative']<.001
    else:
        assert c['probe'] is None
    ranking=KEYS.index('weighted' if arm=='weighted' else 'softtime')
    ids=[]
    scores=[]
    donors=[]
    spectrum=np.zeros((ns,13),float)
    observed=[]
    for g in c['rows']:
        k=g['fan']
        assert k in (2,4)
        loc=np.array(g['indices'],int)
        b=len(loc)
        src=np.array(g['source'])
        paths=np.array(g['slots'])
        quartets=np.array(g['quartets'])
        draw=np.array(g['draw'])
        x=np.array(g['starts'])
        v=np.array(g['donors'])
        y=np.array(g['gain'])
        d=np.array(g['cost'])
        assert x.shape==(b,8) and v.shape==(b,k-1,4,8) and paths.shape==(b,k)
        assert src.shape==y.shape==(b,) and d.shape==draw.shape==(b,k-1)
        assert quartets.shape==(b,k-1,4)
        assert np.array_equal(src,paths[:,0]) and np.array_equal(paths[:,1:],quartets[:,:,0])
        assert (draw>=0).all() and (draw<4).all()
        assert np.isfinite(y).all() and np.isfinite(d).all() and (d>=0).all() and (y>=0).all()
        joined=np.concatenate((x,v.reshape(-1,8)))
        assert np.isfinite(joined).all()
        assert (joined[:,0]>0).all() and (joined[:,0]<350).all()
        assert (joined[:,:2]%1==0).all() and (joined[:,1]>=0).all() and (joined[:,1]<5).all()
        assert (joined[:,2]>0).all() and (joined[:,2]<2.097).all()
        assert (joined[:,[3,4]]>=0).all() and (joined[:,[3,4]]<=1).all()
        np.testing.assert_allclose(joined[:,7],joined[:,2]**2*joined[:,4]*(1.-joined[:,4]),atol=2.e-7,rtol=1.e-6)
        ids.extend(src.tolist())
        ids.extend(quartets.ravel().tolist())
        observed.extend(loc.tolist())
        scores.extend(zip(loc,x[:,ranking],strict=True))
        # The saved order in each low quartet is cyclic, starting with the dropped lane.
        unroll=(np.arange(4)[None,None,:]-draw[:,:,None])%4
        low=np.take_along_axis(v[:,:,:,ranking],unroll,2)
        donors.extend(zip(loc,low.reshape(b,-1),strict=True))
        spectrum[loc,:8]=x
        spectrum[loc,8:]=np.column_stack((np.full(b,k),y,d.sum(1),d[:,0],v[:,:,:,2].mean((1,2))))
    assert sorted(observed)==list(range(ns)) and len(ids)==len(set(ids))==ns+4*nc
    assert min(ids)>=0 and max(ids)<4096 and len(c['relative_error'])==2*len(c['rows'])
    s=np.array([y for _,y in sorted(scores)])
    v=np.concatenate([y for _,y in sorted(donors)])
    assert (np.diff(s)<=0).all() and (np.diff(v)>=0).all() and s[-1]>=v[-1]
    assert (spectrum[:,8]-1).sum()==nc
    if arm=='current':
        assert (spectrum[:,8]==4).sum()==ns//4
        assert (np.diff(spectrum[:,8])<=0).all()
    return spectrum


def collect(root,pilot,arm,pairs):
    job=root/('Fz'+arm.capitalize()+('Pilot' if pilot else 'Run')+VER)
    assert (root.parent/'NIST-official'/(job.name+'.out')).read_text().endswith('DONE\n')
    assert sha(job/'freeze.sha')==CODE
    folder=job/'data/target20/search/SearchGrowplainS74U36'
    ids=range(600,604) if pilot else range(500,564)
    assert len(list(folder.glob('block-*.json')))==2*len(ids)
    assert not list(folder.glob('gradient-*.pt'))
    seen=set()
    blocks=[]
    summary=[]
    for i in ids:
        chunks=[]
        for rank in (0,1):
            f=folder/f'block-{i}-{rank}.json'
            r=json.loads(f.read_bytes())
            z=record(r,arm,i,rank,pilot)
            sig=tuple(r[k] for k in ('slots','first','rng','before','pre_action','end'))
            assert not seen.intersection(sig[:1]) and pairs.setdefault((i,rank),sig)==sig
            seen.add(sig[0])
            chunks.append(z)
            summary.append(dict(index=i,rank=rank,digest=sha(f),err=r['replay_max'],
                                cross=r['local_cost']['probe'],pre_slots=r['pre_slots']))
        blocks.append(np.concatenate(chunks))
    return blocks,summary


def savings(block,what='all'):
    k=block[:,8]
    if what=='all':
        mask=np.ones(len(k),bool)
    elif what in ('four','extra','first'):
        mask=k==4
    elif what=='two':
        mask=k==2
    elif what.startswith('task'):
        mask=block[:,1]==int(what[-1])
    elif what.startswith('w'):
        mask=np.searchsorted([.5,1.,1.5],block[:,2],side='right')==int(what[1])
    else:
        raise ValueError(what)
    b=block[mask]
    gain=b[:,9]
    cost=b[:,10]
    copies=b[:,8]-1
    if what=='extra':
        gain=gain/3
        cost=cost-b[:,11]
        copies=copies-1
    if what=='first':
        gain=gain*2/3
        cost=b[:,11]
        copies=np.ones_like(gain)
    return np.array([float(len(b)),copies.sum(),gain.sum(),cost.sum(),(gain-cost).sum()])


def draws(per,seed=SEED,reps=REPS):
    rng=np.random.default_rng(seed)
    assert per>=1
    stride=np.arange(4)
    return (4*rng.integers(0,per,(reps,per,4))+stride).reshape(reps,per*4)


def summarize(blocks,what,index):
    z=np.stack([savings(b,what) for b in blocks])
    n=len(blocks)
    assert len(z)==n and n%4==0 and index.shape[1]==n
    def pack(t):
        zz=z[t::4] if t is not None else z
        ix=index[:,t::4]//4 if t is not None else index
        series=zz[:,4]
        total=zz.sum(0)
        est=series.mean()
        sim=series[ix].mean(1)
        assert np.allclose(zz[:,4],zz[:,2]-zz[:,3])
        # Net savings per paired two-worker event. Units are gradient norm squared.
        return dict(blocks=len(zz),sources=int(total[0]),copies=int(total[1]),
                    gain=total[2]/len(zz),cost=total[3]/len(zz),net=est,
                    per_copy=total[4]/total[1] if total[1]>0 else None,
                    interval=(2*est-np.percentile(sim,[97.5,2.5])).tolist(),
                    positive=int((series>0).sum()),median=float(np.median(series)),
                    largest_gain=float(zz[:,2].max()),largest_cost=float(zz[:,3].max()))
    result=dict(all=pack(None))
    if what in ('all','four','two','extra','first'):
        for j,t in enumerate(TIMES):
            result[str(t)]=pack(j)
    return result,z


def report(groups):
    n=len(groups['current'])
    assert n==len(groups['weighted']) and n in (4,64)
    idx=draws(n//4)
    by_arm={}
    curves=[]
    weights=['w'+str(i) for i in range(4)]
    tasks=['task'+str(i) for i in range(5)]
    for arm,blocks in groups.items():
        modes=['all','two']+tasks+weights
        if arm=='current':
            modes+=['four','first','extra']
        out={}
        stats={}
        for mode in modes:
            out[mode],stats[mode]=summarize(blocks,mode,idx)
        def check(keys,ref='all',start=0):
            np.testing.assert_allclose(sum(stats[k] for k in keys)[:,start:],
                                       stats[ref][:,start:],rtol=1.e-8,atol=1.e-5)
        check(tasks)
        check(weights)
        if arm=='current':
            check(['two','four'])
            check(['first','extra'],'four',1)
        else:
            check(['two'])
        by_arm[arm]=out
        curves.append(stats['all'][:,4])
    # Paired assessment of local savings relative to each rule's own unbranched law.
    # This is not a comparison of the actual normalized actor gradients.
    diff=curves[1]-curves[0]
    mean=diff.mean()
    contrast=dict(mean=mean,interval=(2*mean-np.percentile(diff[idx].mean(1),[97.5,2.5])).tolist())
    return dict(marginal=by_arm,weighted_minus_current=contrast,seed=SEED,reps=REPS)


def run(root,pilot):
    meta={}
    groups={}
    pairs={}
    for arm in METHODS:
        groups[arm],meta[arm]=collect(root,pilot,arm,pairs)
    summaries={}
    for arm,v in meta.items():
        summaries[arm]=dict(files=[r['digest'] for r in v],error=max(r['err'] for r in v),
                            cross=[r['cross'] for r in v] if pilot else None)
    match=sum(a['pre_slots']==b['pre_slots'] for a,b in zip(*meta.values(),strict=True))
    result=dict(pilot=pilot,policy=POLICY,table=LAW,network=NETS,risk=RISK,code=CODE,raw=summaries,
                matched_reset_workers=len(pairs),matched_slots_workers=match,
                paired=hashlib.sha256(json.dumps(list(pairs.values())).encode()).hexdigest())
    if not pilot:
        result.update(report(groups))
    return result


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('pilot','formal')
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='pilot'),indent=2,allow_nan=False))

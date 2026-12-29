"""Describe when the sensor first registered a force, independently of the original outcomes."""
from pathlib import Path
from collections import defaultdict
import numpy as np
import sys,json
from pose_check import inspect,SEEDS,BOARDS,digest
from pose_features import which,quant,DEPTH

CUTS=(0,1,5,10,25)


def crossing(f,c):
    assert len(f)>0 and np.isfinite(f).all() and (f>=0).all()
    ix=np.flatnonzero(f>c)
    return int(ix[0]) if len(ix) else None


def cues(x,depth):
    # Status before the crossing action. A zero-based action index i consumes pose x[i].
    d,z,u=x
    return [int(which(x)==0),float(d*1000),float(np.rad2deg(u)),float((z-depth)*1000),
            int(d<.01 and -.0025<=z<=depth+.0025)]


def describe(groups,c):
    counts=[]
    paired=[]
    total=any_sibling=0
    for task in range(5):
        source=[r for (_,j,_),v in groups.items() if task==j for r in v if r[0]]
        q=[]
        for _,t,frames,f in source:
            i=crossing(f,c)
            assert i is not None and t==len(f)
            q.append((t==1,i==t-1,t-1-i,*(cues(frames[i],DEPTH[task])),float(f[-1]),
                      float(np.max(f[:-1],initial=0.))))
        counts.extend(q)
    x=np.array(counts)
    def stats(data):
        t,instant,n,ok,d,u,z,near,end,peak=data.T
        return dict(n=len(t),first=int(t.sum()),at_end=int(instant.sum()),
                    last_action_later=int(((instant==1)&(t==0)).sum()),
                    prior_one_four=int(((n>=1)&(n<=4)).sum()),prior_five_plus=int((n>=5).sum()),
                    early_ok=int(ok.sum()),near=int(near.sum()),tilt_deg=quant(u),offset_mm=quant(d),
                    above_mm=quant(z),peak_before_end=quant(peak),end=quant(end))
    for (_,task,_),v in groups.items():
        bad=[r for r in v if r[0] and r[1]>1]
        if not bad:
            continue
        good=[r for r in v if not r[0]]
        choices=[]
        for _,t,frames,f in good:
            i=crossing(f,c)
            if i is not None:
                choices.append([*cues(frames[i],DEPTH[task]),i==0,i==t-1])
        for _,t,frames,f in bad:
            total+=1
            any_sibling+=int(bool(good))
            if choices:
                i=crossing(f,c)
                paired.append(([*cues(frames[i],DEPTH[task]),i==0,i==t-1],np.mean(choices,axis=0)))
    assert total==len(x)-x[:,0].sum()
    def fields(y):
        ok,d,u,z,near,first,at_end=y.T
        return dict(aligned=float(ok.sum()),median_dx=quant(d),median_tilt=quant(u),
                    above=quant(z),near=float(near.sum()),first=float(first.sum()),at_end=float(at_end.sum()))
    return dict(all=stats(x),later=stats(x[x[:,0]==0]),sibling=any_sibling,pairs=len(paired),
                arms=[fields(y) for y in np.array(paired).transpose(1,0,2)] if paired else [])


def run(root):
    p=Path('poseCheck104.json')
    q=Path('poseFeatures104.json')
    ref=json.loads(p.read_bytes())
    audit=json.loads(q.read_bytes())
    assert audit['source']==digest(p) and audit['mode']=='separate_replay'
    rows=defaultdict(list)
    for seed,g,record in zip(SEEDS,BOARDS,ref['records'],strict=True):
        info,batches=inspect(root,seed,g,True)
        assert info==record
        for v,m,h,_ in batches:
            i=0
            for j,t in enumerate(v['length']):
                fault,force,outside,win,late=v['outcome'][j]
                if force or (win and not (fault or outside)):
                    a=np.vstack([np.asarray(v['start_xy_z_tilt'][j],np.float32),m[i:i+t]])
                    f=h[i:i+t,7].copy()
                    assert (f[-1]>50)==bool(force) and (f[:-1]<=50).all()
                    rows[seed,j//512,v['slots'][j]].append((bool(force),t,a,f))
                i+=t
            assert i==len(m)
    assert sum(map(len,rows.values()))==audit['success_count']+audit['force']['total']['n']
    result={str(c):describe(rows,c) for c in CUTS}
    for v in result.values():
        s=v['all']
        assert s['n']==audit['force']['total']['n']
        assert s['first']==audit['slices']['first']['n']
        assert s['n']==s['first']+s['last_action_later']+s['prior_one_four']+s['prior_five_plus']
        assert v['sibling']==audit['slices']['later']['has_win']
    return dict(source=digest(q),cuts=result)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))

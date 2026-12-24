"""Apply three Adam maps to the same paired, dual-card frozen trajectories."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from whole_audit import collect,PIN,INDEX
from whole_stats import ARMS,STAT,COLUMNS,REPS,SEED,draw,compare
from whole_adam import extract,transformed_gram,TRANSFORMS,POLICY
from freeze_report import sha


def inference(g,reps=REPS):
    n=g['clipped'][ARMS[0]].shape[-1]
    w=draw(n,reps)
    radii=[]
    views=[]
    rows={t:{} for t in TRANSFORMS}
    for t in TRANSFORMS:
        for m in ARMS:
            rows[t][m]={}
            for name,point,diff,record in compare(g[t][m],w):
                se=diff.std(axis=0,ddof=1)
                assert np.isfinite(se).all() and (se>0).all()
                radii.append(np.abs(diff/se).max(axis=1))
                table={}
                for i,key in enumerate(STAT):
                    y=point[i]
                    table[key]=dict(value=float(y),se=float(se[i]),
                                    single=(y-np.percentile(diff[:,i],[97.5,2.5])).tolist())
                    views.append(table[key])
                rows[t][m][name]=dict(**record,metrics=table)
    assert len(views)==135
    limit=float(np.percentile(np.maximum.reduce(radii),95))
    for r in views:
        d=r['se']*limit
        r['joint']=[r['value']-d,r['value']+d]
    return dict(replicates=reps,seed=SEED,family=len(views),multiplier=limit,transforms=rows)


def describe(norms):
    z=np.asarray(norms)
    assert z.ndim==1 and np.isfinite(z).all() and z.min()>0.
    return dict(n=len(z),count=int(np.sum(z+1.e-6>1.)),lo=float(z.min()),median=float(np.median(z)),hi=float(z.max()))


def run(jobs,original,policy):
    prior=json.loads(original.read_bytes())
    assert prior['actor']==POLICY==sha(policy) and prior['source']==PIN
    parts={'pilot':['pilot'],'formal':['first','second']}[prior['mode']]
    state=extract(torch.load(policy,weights_only=True,map_location='cpu'))
    stats={t:{m:[] for m in ARMS} for t in TRANSFORMS}
    status={}
    offsets=[]
    comparisons={}
    paired={}
    for p in parts:
        start,n=INDEX[p]
        ref,batch=collect(jobs,'control',p,paired)
        assert batch==prior['files']['control'][len(offsets):len(offsets)+n]
        for m in ARMS:
            y,batch=collect(jobs,m,p,paired)
            assert batch==prior['files'][m][len(offsets):len(offsets)+n]
            cube=torch.cat([ref[:1],y[:3]])
            del y
            if not offsets and m==ARMS[0]:
                for clip in (True,False):
                    comparisons[str(clip)]=state.reference(cube[0,0].double(),clip)
            projected,norms=transformed_gram(cube,state)
            del cube
            for t in TRANSFORMS:
                stats[t][m].append(projected[t])
            for key,vals in zip(COLUMNS,norms,strict=True):
                if key!='control' or m==ARMS[0]:
                    label=key if key=='control' else m+'_'+key
                    status.setdefault(label,[]).extend(vals)
                else:
                    np.testing.assert_array_equal(status['control'][-n:],vals)
        del ref
        offsets.extend(range(start,start+n))
    assert len(offsets)==prior['repetitions'] and len(set(paired.values()))==len(paired)
    out=dict(mode=prior['mode'],policy=POLICY,origin=sha(original),source=PIN,
             t=state.step+1,lr=state.lr,eps=state.eps,betas=[state.b1,state.b2],
             comparisons=comparisons,clipping={k:describe(v) for k,v in status.items()})
    if prior['mode']=='formal':
        out['study']=inference({t:{m:np.stack(v) for m,v in group.items()} for t,group in stats.items()})
    return out


if __name__=='__main__':
    torch.set_num_threads(8)
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))

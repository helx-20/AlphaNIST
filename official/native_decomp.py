"""Couple Gaussian draws on archived actor inputs and decompose expected squared post-limit change."""
import sys,json
from itertools import permutations
from pathlib import Path
import numpy as np
import torch
from guard import limits
from hundred_distance import clipped
from warm_motion import BASE,inputs,network,inference,load,digest,bend_source
from native_scale import ORIGINAL,source,ARMS
from native_panel import TASKS


def attribution(loss):
    """Axis 1 actor network, 2 normalizer, 4 spread. Average increments over six paths."""
    a=np.asarray(loss,dtype=float)
    assert a.shape[0]==8 and np.isfinite(a).all() and (a>=0).all()
    assert np.max(abs(a[0]))<1.e-12
    components=np.zeros((3,*a.shape[1:]))
    for order in permutations((0,1,2)):
        used=0
        for j in order:
            nxt=used+(1<<j)
            components[j]+=(a[nxt]-a[used])/6
            used=nxt
    assert np.allclose(components.sum(0),a[7],atol=1.e-12,rtol=1.e-12)
    return components


def table(centers,spread,bound,factor,groups):
    """E squared command difference to the reference, same unit Gaussian noise on both sides."""
    x=centers[0]
    p=factor*spread[0]
    assert len(centers)==4 and len(spread)==2 and x.ndim==2 and x.shape[1]==8
    assert bound.shape==(7,) and (bound>0).all()
    assert p.shape==(8,) and factor in (1.,.5)
    full=[]
    post=[]
    for mask in range(8):
        y=centers[mask%4]
        q=factor*spread[mask//4]
        assert x.shape==y.shape and p.shape==q.shape and (q>0).all()
        raw=(x-y)**2+(p-q)**2
        applied=raw.copy()
        applied[:,:7]=clipped(x[:,:7],p[:7],y[:,:7],q[:7],bound)
        assert np.isfinite(applied).all() and (applied<=raw).all() and (applied>=0).all()
        full.append(raw)
        post.append(applied)
    ans={}
    for label,keep in groups.items():
        rows=int(keep.sum())
        assert rows>0
        r=np.array([v[keep].mean(0) for v in full])
        z=np.array([v[keep].mean(0) for v in post])
        f=attribution(r)
        g=attribution(z)
        assert np.allclose(f[2],(factor*(spread[0]-spread[1]))**2)
        assert np.array_equal(z[:,7],r[:,7]) and np.array_equal(f[:,7],g[:,7])
        ans[label]=dict(n=rows,raw=r.tolist(),applied=z.tolist(),raw_parts=f.tolist(),
                        parts=g.tolist())
    return ans


def measure(root,age):
    torch.manual_seed(140273)
    obs,groups,probe=inputs(root,BASE)
    pi=network(obs)
    path,receipt=bend_source.source(root,'b116bendw113')
    assert digest(path)==receipt['sha']==ORIGINAL and receipt['age']==113000
    a=load(path)['actor_state_dict']
    anchor,s=inference(pi,obs,a)
    masks={k:groups[k].numpy() for k in ('uniform','guided','before_safety')}
    assert [int(m.sum()) for m in masks.values()]==[9600,9600,901]
    assert len(TASKS)==5
    task=np.tile(np.repeat(np.arange(5),20),96)
    for j in range(5):
        k=np.zeros(len(anchor),dtype=bool)
        k[masks['uniform']]=task==j
        assert k.sum()==1920
        masks['task'+str(j)]=k
    assert np.array_equal(masks['task4'],groups['uniform_rj45'].numpy())
    bound=limits('cpu',.9).double().numpy()
    rows={}
    for v in ARMS:
        b,h,r=source(root,'native'+v+'n'+str(age))
        assert h['source']==r['checkpoint']['sha'] and r['checkpoint']['iteration']==age*1000
        y,t=inference(pi,obs,b)
        z,t2=inference(pi,obs,b,normalizer=a)
        w,s2=inference(pi,obs,a,normalizer=b)
        assert torch.equal(s,s2) and torch.equal(t,t2)
        means=[u.numpy() for u in (anchor,z,w,y)]
        sd=[u.numpy() for u in (s,t)]
        values={str(f):table(means,sd,bound,f,masks) for f in (1.,.5)}
        for item in values.values():
            for key in ('parts','applied','raw','raw_parts'):
                assert np.allclose(item['uniform'][key],np.mean([item['task'+str(j)][key] for j in range(5)],0))
        rows[v]=dict(source=h['source'],sd=t.tolist(),cells=values)
    return dict(base=ORIGINAL,start=s.tolist(),age=age,probe=probe,limit=bound.tolist(),tasks=list(TASKS),
                axes=['actor','normalizer','spread'],rows=rows)


if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.inference_mode():
        print(json.dumps(measure(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,indent=1))

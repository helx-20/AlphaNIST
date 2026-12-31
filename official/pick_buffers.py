"""Read-only interchange of input statistics on two trials. Uses no evaluation observations."""
from itertools import permutations,product
from pathlib import Path
import json,sys
import numpy as np
import torch

from actor_audit import network,inputs,inference,shifts
from five_banks import BASE
from wpick_panel import parent,BASE as ORIGIN,source,confirm,label,CODES,ARMS,digest
from guard import limits
from state_risk import load
from motion_path import expected

HERE=Path(__file__).resolve().parent
PINS={85:'9afa4c7408e9d24dc56e4e2050ca8f1b8611277e0dce4c31618c082cb689103e',
      86:'0d6c142aa6b1cfff960c807a310d57bd1b31a8be50fdb500009b784639f80277'}
STD='distribution.std_param'
FEATURES=('network','statistics','noise')
NORMAL={'obs_normalizer.'+k for k in ('count','_mean','_std','_var')}
LEVELS=('uniform','before_safety')


def vectors(y):
    """Mean of all orders of replacing the parameters. Values are tensors, not distances."""
    n=len(next(iter(y)))
    assert n in (2,3) and set(y)==set(product((0,1),repeat=n))
    start=y[(0,)*n]
    end=y[(1,)*n]
    assert start.shape[-1]==8 and all(v.shape==start.shape and torch.isfinite(v).all() for v in y.values())
    parts={k:[] for k in FEATURES[:n]}
    for order in permutations(range(n)):
        i=(0,)*n
        for j in order:
            k=(*i[:j],1,*i[j+1:])
            parts[FEATURES[j]].append(y[k]-y[i])
            i=k
    parts={k:torch.stack(v).mean(0) for k,v in parts.items()}
    torch.testing.assert_close(sum(parts.values()),end-start,rtol=1e-11,atol=1e-11)
    return dict(**parts,total=end-start)


def profile(parts,base):
    """Lengths, signed projections and non-additive component sizes on a common reference scale."""
    assert base.shape==(8,) and (base>0).all()
    data={k:y/base for k,y in parts.items()}
    def stats(idx):
        z=data['total'][:,idx]
        denom=z.square().mean()
        rms={k:float(v[:,idx].square().mean().sqrt()) for k,v in data.items()}
        projection={k:(float((v[:,idx]*z).mean()/denom) if denom>1.e-22 else None)
                    for k,v in data.items() if k!='total'}
        if denom>1.e-22:assert abs(sum(projection.values())-1.)<1.e-9
        return dict(rms=rms,projection=projection)
    return {'all':stats(slice(None)),'four':stats([3]),'rest':stats([j for j in range(8) if j!=3])}


def gap(x,y,sigma):
    """Forward and reverse KL coincide for policies with equal diagonal covariance before clipping."""
    assert x.shape==y.shape and x.ndim==2 and x.shape[1]==8
    assert sigma.shape==(8,) and (sigma>0).all()
    cost=.5*((y-x)/sigma).square()
    kl=cost.sum(1)
    return dict(per_axis=cost.mean(0).tolist(),avg=float(kl.mean()),median=float(kl.median()),
                p95=float(torch.quantile(kl,.95)),rms4=float(((x[:,3]-y[:,3])/sigma[3]).square().mean().sqrt()))


def by_group(means,std,base,limit):
    raw=profile(vectors(means),base)
    cube={(i,j,k):expected(mu,std[k],limit) for (i,j),mu in means.items() for k in (0,1)}
    executed=profile(vectors(cube),base)
    background=gap(means[0,0],means[0,1],std[0])
    focus=gap(means[1,1],means[1,0],std[1])
    return dict(pre=raw,post=executed,other=background,focus=focus)


def read_actor(path,meta):
    assert digest(path)==meta['sha']
    p=load(path)['actor_state_dict']
    assert {k for k in p if k.startswith('obs_normalizer.')}==NORMAL
    assert p[STD].shape==(8,) and (p[STD]>0).all()
    assert int(p['obs_normalizer.count'])==16515203072+(meta['age']-84000)*262144
    torch.testing.assert_close(p['obs_normalizer._std'],p['obs_normalizer._var'].sqrt())
    return p


def run(root):
    torch.manual_seed(118484)
    obs,g,inputs_meta=inputs(root,BASE)
    net=network(obs)
    limit=limits('cpu',.9).double()
    clusters={k:int(g[k].sum()) for k in LEVELS}
    assert clusters==dict(uniform=9600,before_safety=901)
    p,b=parent.source(root,ORIGIN)
    start=read_actor(p,b)
    base=start[STD].double()
    rows={}
    for age,h in PINS.items():
        f=HERE/f'wpickPoint{age}.json'
        assert digest(f)==h
        ref=json.loads(f.read_bytes())['training']
        confirm(age,ref)
        assert ref[ORIGIN]==b
        states={}
        for m,code in zip(ARMS,CODES,strict=True):
            name=label(m,age)
            src,data=source(root,name)
            assert ref[name]==data
            states[code]=read_actor(src,data)
        for code in ('R','P'):
            params=[states[code],states['W']]
            std=[r[STD].double() for r in params]
            means={}
            for i,j in product(range(2),repeat=2):
                mu,s=inference(net,obs,params[i],params[j])
                assert torch.equal(s,std[i])
                means[i,j]=mu
            groups={t:by_group({k:x[g[t]] for k,x in means.items()},std,base,limit) for t in LEVELS}
            rows[code+str(age)]=dict(shift=shifts(*params),by=groups,sd=[s.tolist() for s in std],
                    actors=[ref[label(m,age)]['sha'] for m in ('mixed' if code=='R' else 'plain','wpick')])
    return dict(inputs=inputs_meta,rows=rows,pins=PINS,counts=clusters,reference=base.tolist(),
                origin=b['sha'],limit=limit.tolist())


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))

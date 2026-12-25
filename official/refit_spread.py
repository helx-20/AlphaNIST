"""Exploratory paired-batch sensitivity for calibration; conditional on the partial fit."""
from pathlib import Path
import json
import numpy as np
import sys
import torch
from freeze_report import sha
from refit_panels import collect,iterate,sources,NAMES,AGES
from refit_head import scores
from refit_fit import receipt,signature,fit_xy,deliver
from refit_valid import vector

HOLD='af1cb8d498a5b4f7562801c7bb58dab18729fc837115b9a8af36cae0996a7edc'
SEED=7621255
N=10000


def interval(data,mean,generator):
    # Columns are count, observed, predicted (old, new). Keep the two GPUs together.
    x=np.asarray(data,dtype=float).reshape(-1,2,4).sum(1)
    assert len(x) in (16,32)
    n=x[:,0].sum()
    def est(v):
        a=v[:,1:]/v[:,0,None]
        return np.column_stack((a,a[:,1:]-a[:,0,None]))
    summed=x.sum(0)
    center=est(summed[None])[0]
    check=[mean['old_gpu']['observed'][2],mean['old_gpu']['prediction'][2],mean['refit_cpu']['prediction'][2]]
    np.testing.assert_allclose(check,center[:3],atol=1.e-8,rtol=1.e-12)
    assert n==mean['old_gpu']['n']
    counts=generator.multinomial(len(x),np.full(len(x),1./len(x)),size=N)
    reps=counts@x
    assert (reps[:,0]>0).all() and (summed[0]>x[:,0]).all()
    boot=est(reps)
    deleted=est(summed-x)
    return dict(points=center.tolist(),interval=np.quantile(boot,[.025,.975],axis=0).T.tolist(),
                leave_one=np.stack((deleted.min(0),deleted.max(0)),1).tolist(),pairs=len(x),sums=x.tolist())


def main(jobs,base):
    torch.set_num_threads(2)
    path=base/'refitHold76.json'
    assert sha(path)==HOLD
    doc=json.loads(path.read_bytes())
    old,logs=sources(base)
    args=collect(jobs,old,logs)
    assert receipt(*args)==doc['data']
    x,y,held=args[:3]
    fit=fit_xy(x[~held],y[~held])
    assert signature(fit)==doc['partial']
    rows={}
    for k,i,j,r,f,(y,w,mask,random,_,pred,_,_) in iterate(jobs,logs,True):
        age=r['at']
        s=f['src']
        p=f['panel']
        new,_=scores(old,dict(params=fit),p['x'],p['v'],torch.full((len(p['v']),),age),p['origin'])
        val=torch.stack([vector(v,w)[:,2] for v in (y,pred[s],new[s,1])],dim=1)
        pool=rows.setdefault(NAMES[k],{}).setdefault(str(age),{})
        for key,q in [('union',torch.ones_like(mask)),('price',mask),('random',random)][:2+k]:
            pool.setdefault(key,[]).append([int(q.sum()),*val[q].sum(0).tolist()])
    rng=np.random.default_rng(SEED)
    stats={name:{age:{key:interval(data,doc['holdout'][name][age][key],rng) for key,data in per.items()}
                 for age,per in part.items()} for name,part in rows.items()}
    out=dict(source=HOLD,seed=SEED,reps=N,groups=stats,
             columns=['observed','old','new','old_error','new_error'])
    deliver(out,base/'refitSpread76.json')
    for name in NAMES:
        z=stats[name]['32']['price']
        print(name,z['points'],z['interval'][0],z['interval'][-1],z['leave_one'][0])


if __name__=='__main__':
    main(Path(sys.argv[1]),Path.cwd())

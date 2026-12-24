"""Model-based extra-copy contrasts. Never treat one measured pair as independent copies."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from cycle_fit import PREFIX,read
from cycle_rule import REF,POP,MAX,TIMES
from cycle_analysis import HEAD
from multi_cost import benefit
from sibling_residual import iterate,BASE
from freeze_report import sha


def old_jobs(jobs,proof,centers):
    for i,j,x,pack in iterate(jobs,proof,centers):
        root=jobs/('FzJudge'+('First' if i<4032 else 'Second')+'fz10')/PREFIX
        base=read(root,i,j,'judge')[0]['reference']
        p=pack['panel']
        o=p['order'][2*REF:]
        ids=o[p['active'][o]].numpy()
        w=p['origin'][ids].double().numpy()
        prob=p['p'][ids].double().numpy()
        failure=w*w*prob*(1.-prob)
        vals=[p['score'][ids].numpy(),failure,failure/np.maximum(8.,p['estimate'][ids].numpy())]
        scores=[(y,np.zeros_like(y)) for y in vals]
        yield i,j,x[:,:8],x[:,9:12].astype(bool),ids,scores,base


def price_jobs(jobs,proof,centers):
    from fork_calibrate import predict
    from cycle_price import CHECK,COST,RULES
    import os
    f=Path(os.environ['FORK_PRICE']) if 'FORK_PRICE' in os.environ else Path(__file__).with_name('forkPrice76.json')
    assert sha(f)==CHECK
    fit=json.loads(f.read_bytes())['partitions']['combined']
    d=json.loads(proof.read_bytes())
    assert d['version']=='fz14' and d['calibration']==CHECK and d['batches']==64
    assert d['fit']==sha(centers) and d['history']==BASE and not d['pilot']
    assert d['statistics']['group']==list(RULES)
    for r in d['raw']:
        i,j=r['index'],r['rank']
        root=jobs/('FzJudge'+('First' if i<7032 else 'Second')+'fz14')
        assert sha(root/'freeze.sha')==d['source']
        folder=root/PREFIX
        row,h=read(folder,i,j,'judge')
        file=folder/f'fit-{i}-{j}.pt'
        assert h==r['sha'] and sha(file)==r['file']==row['file']
        x=np.array(row['forks'],float).reshape(-1,8)
        use=np.array(row['members'],bool).reshape(-1,5)
        p=torch.load(file,weights_only=True,map_location='cpu')['panel']
        pool=p['order'][2*REF:]
        ix=pool[p['active'][pool]].numpy()
        pred=p['y'][ix].double().numpy()
        pred[:,0]*=p['origin'][ix].double().numpy()**2
        adj,_=predict(pred,fit)
        g,t=pred.T
        u,v=adj.T
        scores=[(g,COST*t),(u,COST*v),(u/np.maximum(v,8.),np.zeros_like(u)),
                (g/np.maximum(t,8.),np.zeros_like(g))]
        np.testing.assert_allclose(np.array([a-b for a,b in scores]).T,p['grid'][ix].numpy(),
                                   rtol=2.e-12,atol=3.e-10)
        yield i,j,x,use[:,1:],ix,scores,row['reference']


def totals(x):
    """Each column is for one rule. Last axis is ref cost, ref variance, two pairs of cost and gain."""
    c,v=x[...,0],x[...,1]
    assert x.shape[-1]==6 and (v>0).all() and (c>0).all()
    d=x[...,2::2]/c[...,None]
    g=x[...,3::2]/v[...,None]
    both=d-g-d*g
    return np.concatenate((both,both[...,1:]-both[...,0:1]),axis=-1)


def inference(x,names,reps=10000):
    assert x.shape==(4,16,len(names),6)
    avg=x.mean((0,1))
    point=totals(avg)
    seed=764812
    rng=np.random.default_rng(seed)
    pool=[]
    for i in range(0,reps,300):
        idx=rng.integers(0,16,size=(min(300,reps-i),4,16))
        pool.append(x[np.arange(4)[None,:,None],idx].mean((1,2)))
    draws=totals(np.concatenate(pool))
    sd=draws.std(0,ddof=1)
    fixed=(np.ptp(draws,axis=0)==0)|(sd==0)
    z=np.abs(draws-point)/np.where(fixed,1.,sd)
    k=float(np.percentile(np.where(fixed,0.,z).max((1,2)),95))
    diff={}
    for i,name in enumerate(names):
        row=diff[name]={}
        for t,key in enumerate(['binary','multi','delta']):
            r=dict(net=float(point[i,t]),constant=bool(fixed[i,t]))
            if not r['constant']:
                r['joint']=(point[i,t]+k*sd[i,t]*np.array([-1.,1.])).tolist()
            row[key]=r
    return dict(ages=x.mean(1).tolist(),average=avg.tolist(),names=names,
                seed=seed,reps=reps,multiplier=k,family=point.size,differences=diff)


def run(jobs,proof,centers):
    previous=json.loads(proof.read_bytes())
    old=sha(proof)==BASE
    if old:
        names=HEAD[1:]
        stream=old_jobs(jobs,proof,centers)
        start=4000
    else:
        from cycle_price import RULES
        names=RULES[1:]
        stream=price_jobs(jobs,proof,centers)
        start=7000
    amounts=[]
    ranks=[]
    for i,j,x,use,avail,scores,ref in stream:
        assert (i,j)==(start+len(amounts)//2,len(amounts)%2)
        assert ref['count']==REF and use.shape==(len(x),len(names))
        measured=x[:,0].astype(int)
        assert np.all(np.diff(measured)>0)
        parts=[]
        choices=[]
        for a,(g,d) in enumerate(scores):
            count,amount,selected=benefit(g,d,avail,measured,x[:,4:6].mean(1),x[:,6],MAX)
            np.testing.assert_array_equal(np.sort(selected),measured[use[:,a]])
            parts.append(np.r_[ref['length']/REF,ref['variance']/REF,amount/POP])
            choices.append(count)
        amounts.append(parts)
        ranks.append(choices)
    assert len(amounts)==128
    per=np.asarray(ranks).reshape(16,4,2,len(names),10)
    audit=inference(np.asarray(amounts).reshape(16,4,2,len(names),6).mean(2).transpose(1,0,2,3),names)
    check=previous['statistics']['comparisons']['all']
    counts={}
    for r,name in enumerate(names):
        np.testing.assert_allclose(audit['differences'][name]['binary']['net'],check[name]['net'],atol=1.e-13)
        q=per[:,:,:,r,:]
        s=q.sum((0,1,2))
        assert s[1:4]@np.arange(1,4)<=128*MAX
        counts[name]=dict(retained=s[:4].tolist(),threshold=s[4:6].tolist(),ties=s[6:8].tolist(),
                          panels=s[8:].tolist(),by_age=q.sum((0,2)).tolist())
        if old:
            assert s[:4].sum()==s[1:4]@np.arange(1,4)==128*MAX
    return dict(proof=sha(proof),start=start,pop=POP,times=TIMES,cap=MAX,counts=counts,stats=audit)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))

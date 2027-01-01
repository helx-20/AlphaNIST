"""Three noise levels across simulator versions at the original 84k actor, no training."""
import json,sys
from pathlib import Path
import numpy as np
from clean_panel import panel,parse,digest,CERT,TASKS,SEEDS
from clean_pair import classes
from clean_review import BASE

GRID='0bd1e7b4331382efd8c4d6b9eb704357d2db9c89cb97bda95a9cda6c1a73defe'
PRIOR='506aa07210556667a2a285683e532949960f54a93b1a36db8fa877f583c6227a'
PAIR=(('s84plain84','origin84',1.),('g78r3','osix84',.6),('g78r2','ofour84',.4))
Z=2.3939797998185104  # Two sided 95% Bonferroni, three contrasts.


def count(a,b,take):
    assert a.shape==b.shape==take.shape and take.dtype==bool and a.ndim==1
    assert np.isin(a,[0,1,2,3]).all() and np.isin(b,[0,1,2,3]).all()
    m=np.bincount(4*a[take]+b[take],minlength=16).reshape(4,4)
    return m.astype('int64')


def variance(slots,a,b):
    assert slots.shape==a.shape==b.shape
    _,ix=np.unique(slots,return_inverse=True)
    n=np.bincount(ix)
    d=(b==0).astype(int)-(a==0)
    k=len(n)
    assert k>1
    u=np.bincount(ix,weights=d)-n*d.mean()
    return k,k/(k-1)*float(u@u)


def level(root,manifest,report,screen,key,job,scale,base=BASE,critical=Z):
    cert=root/'screen130/v1'
    folder=root/'clean132'/job
    p=panel(folder,cert/'screen130.json',base,scale)
    assert p['distinct']==37529 and p['screen']==CERT and p['scale']==scale
    if scale!=1.:
        model=manifest['models'][key]
        assert base==BASE and model['key']==key and model['source']==BASE and model['multiplier']==scale and not model['mean_only']
        actor=model['sha']
    else:
        actor=base
    cards=[]
    totals=np.zeros((5,4,4),dtype=np.int64)
    replaced=np.zeros_like(totals)
    intact=np.zeros_like(totals)
    sse=0.
    nslot=0
    same_obs=0
    for k,r in enumerate(report['records'],1):
        seed=r['seed']
        before=root/'fiveBanks'/str(seed)/(key+'.json')
        after=folder/f'{seed}.json'
        row,ids,f=parse(after,screen,k,base,scale)
        rec=r['models'][key]
        assert digest(before)==rec['record'] and row==p['rows'][k-1]
        assert rec['sha']==actor
        old,new=[json.loads(p.read_bytes()) for p in (before,after)]
        assert old['bank']==new['bank']==r['bank']
        assert old['quick_per_task']==4096 and old['horizon_steps']==375
        trials=old['trials']
        assert len(trials)==8
        for j,(x,y) in enumerate(zip(trials,new['trials'],strict=True)):
            assert x['sha']==actor and y['sha']==base and x['seed']==y['seed']==seed+j
            assert all(x[l]==y[l] for l in ('flags','lane','task','names'))
            assert x['initial']==r['initial'][j]
            assert x['factor']==y['factor']==.9 and x['excluded']==y['excluded']==0
        legacy=np.asarray([x['slots'] for x in trials])
        path=cert/f'mask{k}.bin'
        assert digest(path)==screen['rows'][k]['mask']
        exclude=np.fromfile(path,dtype=np.uint8).astype(bool)
        assert legacy.shape==ids.shape==(8,2560) and exclude.shape==(8192,)
        assert legacy.min()>=0 and legacy.max()<8192 and not exclude[ids].any()
        mismatch=exclude[legacy]
        assert np.array_equal(mismatch,legacy!=ids)
        diff=np.array([x['initial']!=y['initial'] for x,y in zip(trials,new['trials'])])
        assert np.array_equal(diff,mismatch.any(1))
        same_obs+=int((~diff).sum())
        a=classes(np.asarray([x['outcome'] for x in trials]).reshape(-1,5))
        b=classes(f)
        assert int((a==0).sum())==rec['success']
        tg=np.tile(np.repeat(np.arange(5),512),8)
        for i in range(5):
            take=tg==i
            totals[i]+=count(a,b,take)
            replaced[i]+=count(a,b,take&mismatch.ravel())
            intact[i]+=count(a,b,take&np.repeat(~diff,2560))
            keep=take&~mismatch.ravel()
            slots,v=variance(legacy.ravel()[keep],a[keep],b[keep])
            nslot+=slots
            sse+=v
        cards.append(dict(seed=seed,before=r['logs'][key]['gpu'],after=row['device'][1],node=row['node'],
                          previous=rec['record'],current=row['sha']))
    t=totals.sum(0)
    m=replaced.sum(0)
    s=t-m
    assert int(t[0].sum())==report['totals'][key]['success']
    assert int(t[:,0].sum())==p['counts'][1]
    assert t.sum()==102400 and m.sum()==9 and same_obs==32 and intact.sum()==81920
    assert (totals-replaced-intact>=0).all()
    delta=int(s[:,0].sum()-s[0].sum())
    pp=100./int(s.sum())
    err=pp*sse**.5
    u=delta*pp
    return dict(key=key,job=job,noise=scale,actor=actor,records=cards,total=t.tolist(),by_task=totals.tolist(),
                replaced=replaced.tolist(),identical=intact.tolist(),slots=nslot,retained=s.tolist(),
                change=delta,pp=u,se_pp=err,ci_pp=[u-critical*err,u+critical*err])


def main(root,limit=3):
    here=Path(__file__).parent
    assert limit in (1,2,3)
    def read(p,sha):
        assert digest(p)==sha
        return json.loads(p.read_bytes())
    meta=read(here/'noiseGrid78.json',GRID)
    d=read(here/'noiseGrid78full.json',PRIOR)
    assert d['machine']=='original' and d['trials']==102400 and d['slots']==37530
    assert [r['seed'] for r in d['records']]==list(SEEDS[1:])
    m=read(root/'screen130/v1/screen130.json',CERT)
    rows=[level(root,meta,d,m,*arg) for arg in PAIR[:limit]]
    assert len({r['slots'] for r in rows})==1
    return dict(source=BASE,screen=CERT,manifest=GRID,previous=PRIOR,order=TASKS,critical=Z,rows=rows)


if __name__=='__main__':
    print(json.dumps(main(Path(sys.argv[1])),allow_nan=False,indent=2))

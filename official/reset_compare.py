"""Two budgets, three predeclared error contrasts, paired over independently reset batches."""
from pathlib import Path
import hashlib
import json
import sys
import torch
import numpy as np
from freeze_report import POLICY,NETS,LAW,RISK,sha,D,gram
from freeze_stats import trace_resample,SEED,REPS
from fork_variance import paired_gram

CODE='ccb4bcc57648ac2031b559eda6bd68e0fd29915dceb885ef38aad682d2446b3d'
METHODS=('control','roulette','fresh')


def validate(r,m,i,rank):
    assert r['arm']==m and r['index']==i and r['rank']==rank and rank in (0,1)
    assert r['actor']==POLICY and r['table']==LAW and r['risk']==RISK and r['nets']==NETS
    assert r['seed']==7700000+20*i+rank and r['warm']==352
    assert sum(r['ages'])==4096 and r['ages'][-1]==0 and min(r['ages'])>=0
    assert sum(r['incoming'])==4096 and r['incoming'][0]==0
    assert r['totals'][0]==0 and r['replay_max']==0.
    assert 0<r['mass']<4096*32*2.8
    starts=np.array(r['starts'])
    assert starts.shape==(384,2) and starts.dtype.kind=='i'
    assert (starts[0]==4096).all() and (starts>=0).all() and (starts<=4096).all()
    assert r['drawn']==int(starts[:,0].sum())+r['unused_final']
    assert r['ages'][0]==starts[352,0] and r['totals'][1]==starts[353:,0].sum()+r['unused_final']
    assert r['copies']==r['forks']
    spent=np.zeros(384,int)
    if m=='control':
        assert not r['active'] and not r['allocation'] and r['copies']==0
        assert r['incoming'][2]==4096
        requested=0
    else:
        t,live,free,wish,n=np.array(r['allocation']).T
        np.testing.assert_array_equal(t,np.arange(8,384,8))
        np.testing.assert_array_equal(starts[t,0],free)
        np.testing.assert_array_equal(wish,np.minimum(20,live//5))
        np.testing.assert_array_equal(n,np.minimum(wish,free//2))
        assert (live+free<=4096).all() and (live>=0).all() and r['copies']==n.sum()
        assert r['active']==[[int(j),int(v),int(v)] for j,v in zip(t-352,n) if j>=0 and v]
        spent[t]=n
        requested=int(wish.sum())
        if m=='fresh':
            assert r['incoming'][3]==0
    np.testing.assert_array_equal(starts[:,0]-starts[:,1],spent if m=='fresh' else 0*spent)
    return np.array([requested,r['copies'],spent[352:].sum(),starts[:,0].sum(),starts[:,1].sum(),
                     starts[352:,0].sum(),starts[352:,1].sum(),r['unused_final'],*r['totals'][1:],
                     *r['incoming'],r['mass']])


def compare(a,b,c,reps=REPS):
    n=len(a)
    assert n==len(b)==len(c) and n>=2 and a.ndim==b.ndim==c.ndim==2
    w=np.random.default_rng(SEED).multinomial(n,[1./n]*n,size=reps).astype(float)
    aa=gram(a)
    va,_=trace_resample(aa,w)
    rows={}
    errors={}
    for m,x in zip(METHODS[1:],(b,c)):
        bb=gram(x)
        dd=gram(x-a)
        row=paired_gram(aa,bb,dd)
        rows[m]=row
        vx,_=trace_resample(bb,w)
        _,shift=trace_resample(dd,w)
        dv=row['candidate']-row['control']
        errors[m]=(vx-va)-(n-1.)/n*dv+shift-dd.mean()
    direct='fresh_minus_roulette'
    rows[direct]={k:rows['fresh'][k]-rows['roulette'][k] for k in ('candidate','shift','delta','relative')}
    errors[direct]=errors['fresh']-errors['roulette']
    radius=float(np.percentile(np.maximum.reduce([abs(e) for e in errors.values()]),95))
    for k,r in rows.items():
        assert np.isfinite(errors[k]).all()
        r['single']=(r['delta']-np.percentile(errors[k],[97.5,2.5])).tolist()
        r['simultaneous']=[r['delta']-radius,r['delta']+radius]
    return dict(rows=rows,n=n,reps=reps,seed=SEED,radius=radius)


def collect(root,pilot,m,paired):
    job=root/('Fz'+m.capitalize()+('Pilot' if pilot else 'Run')+'fz5')
    assert (root.parent/'NIST-official'/(job.name+'.out')).read_text().endswith('DONE\n')
    assert sha(job/'freeze.sha')==CODE
    folder=job/'data/target20/search/SearchGrowplainS74U36'
    ids=range(1100,1102) if pilot else range(1000,1064)
    assert len(list(folder.glob('block-*.json')))==2*len(ids)
    assert len(list(folder.glob('gradient-*.pt')))==len(ids)
    out=np.empty((len(ids),D),float)
    summary=[]
    hashes=[]
    for j,i in enumerate(ids):
        for rank in (0,1):
            f=folder/f'block-{i}-{rank}.json'
            r=json.loads(f.read_bytes())
            hashes.append(sha(f))
            summary.append(validate(r,m,i,rank))
            sig=tuple(r[k] for k in ('slots','first','rng','before','end'))
            assert paired.setdefault((i,rank),sig)==sig
        f=folder/f'gradient-{i}.pt'
        data=torch.load(f,map_location='cpu',weights_only=True)
        hashes.append(sha(f))
        assert 'native' in data and set(data).issubset({'native','retained'})
        key='retained' if m=='roulette' else 'native'
        v=data[key]
        assert v.dtype==torch.float32 and v.shape==(D,) and torch.isfinite(v).all()
        out[j]=v.numpy()
    c=np.stack(summary).sum(0)
    names=('requested','copies','counted_copies','renewals','started','counted_renewals','counted_started',
           'after','done','success','safety','quarter','half','whole','retained')
    assert len(c)==len(names)+1 and np.all(c[:-1]==c[:-1].astype(int))
    results=dict(zip(names,map(int,c[:-1]),strict=True))
    results.update(hashes=hashes,mass=float(c[-1]),
                   actual_rate=10000.*results['counted_started']/(len(ids)*32*8192),
                   copy_rate=10000.*results['counted_copies']/(len(ids)*32*8192))
    return out,results


def run(root,pilot):
    paired={}
    meta={}
    params=[]
    for method in METHODS:
        vec,meta[method]=collect(root,pilot,method,paired)
        params.append(vec)
    assert len(set(r[0] for r in paired.values()))==len(paired)
    return dict(pilot=pilot,policy=POLICY,table=LAW,network=NETS,risk=RISK,code=CODE,records=meta,
                paired=hashlib.sha256(json.dumps(list(paired.values())).encode()).hexdigest(),
                comparison=compare(*params))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('pilot','formal')
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='pilot'),indent=2,allow_nan=False))

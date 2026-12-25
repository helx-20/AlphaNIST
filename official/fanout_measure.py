"""All eligible forecasts and a design-weighted independent random label sample."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from fork_tasks_read import unit,read,PREFIX,sha,REF,FULL,MAX,PANELS,COLS
from fanout_bound import CUTS,memberships,relaxation,analyze

POP=FULL-2*REF
STUDIES=(12,14,18)


def extract(r,f,v):
    base,x,_=unit(r,f,v)
    panel=f['panel']
    order=panel['order'].numpy()[2*REF:]
    pool=order[panel['active'].numpy()[order]]
    n=len(pool)
    assert MAX<=n<=POP==3840
    h,d=panel['pred' if v==18 else 'y'].double().numpy()[pool].T
    w=panel['origin'].double().numpy()[pool]
    u=2*w*w*h
    key=u/d
    src=f['src'].numpy()
    ix=np.flatnonzero(x[:,COLS.index('random')])
    take=src[ix]
    np.testing.assert_array_equal(np.sort(take),np.sort(pool[:MAX]))
    assert len(ix)==24
    pos=np.full(FULL,-1)
    pos[pool]=np.arange(n)
    y=x[ix]
    def col(k):
        return y[:,COLS.index(k)]
    np.testing.assert_allclose(2*col('pred_raw'),u[pos[take]])
    np.testing.assert_allclose(col('pred_d'),d[pos[take]])
    np.testing.assert_allclose(col('eligible'),n)
    bins=memberships(key,key[pos[take]])
    known=memberships(key,key)
    np.testing.assert_allclose(known.sum(0)/n,np.diff(CUTS),rtol=2.e-10)
    z=np.c_[np.ones(MAX),col('d'),2*col('raw')]
    summed=bins.T@z*(n/MAX)/POP
    np.testing.assert_allclose(summed.sum(0),z.mean(0)*n/POP)
    return np.r_[base[:2],summed.ravel()],np.c_[d,u],known.T@np.c_[np.ones(n),d,u]/POP


def collect(jobs,root,projection=None):
    five={}
    observed={}
    panel={}
    pairs=set()
    shared=set()
    for version in STUDIES:
        name,digest,start,n=PANELS[version]
        doc=root/(name+'76formal.json')
        assert sha(doc)==digest
        data=json.loads(doc.read_bytes())
        rows=data['records' if version==18 else 'raw']
        lookup={(r['index'],r['rank']):r for r in rows}
        by_age={}
        total=n*(4 if version==18 else 2)
        assert len(lookup)==len(rows)==total*2
        for i in range(start,start+total):
            tag=('First','Second','Third','Fourth')[(i-start)//n]
            folder=jobs/('FzJudge'+tag+'fz'+str(version))/PREFIX
            batch=[]
            for rank in range(2):
                r,code=read(folder,i,rank,'judge')
                f=folder/f'fit-{i}-{rank}.pt'
                row=lookup[i,rank]
                assert sha(f)==r['file']==row['file'] and row['sha']==code
                assert r['random']==row.get('rng',row.get('random')) and r['random'] not in pairs
                pairs.add(r['random'])
                shared.add((r['actor'],r['head'],r['calibration'],r['table'],r['risk'],r['nets']))
                assert r['head']==data['head'] and r['actor']==data['policy']
                x,y,forecast=extract(r,torch.load(f,map_location='cpu',weights_only=True),version)
                panel.setdefault(r['at'],[]).append(y)
                five.setdefault(r['at'],[]).append(forecast)
                if rank:
                    assert age==r['at']
                age=r['at']
                batch.append(x)
            by_age.setdefault(age,[]).append(np.mean(batch,axis=0))
        assert len(by_age)==4
        for age,b in by_age.items():
            assert len(b)==total//4
            observed.setdefault(age,[]).append(np.stack(b))
    assert len(shared)==1 and len(pairs)==1280 and set(observed)=={8,16,24,32,64,96,128}
    out=analyze(observed)
    for age,s in panel.items():
        a=out['ages'][str(age)]
        num=sum(a['batches'])*2*POP
        d,u=np.vstack(s).T/num
        mass=np.ones_like(d)/num
        np.testing.assert_allclose(a['alive'],mass.sum(),rtol=1.e-11)
        a['predicted']=relaxation(a['cost'],a['variance'],d,u,mass)
        if projection is not None:
            mass,dc,uc=np.mean(five[age],axis=0).T
            b=relaxation(a['cost'],a['variance'],dc,uc,mass)
            np.testing.assert_allclose([b['cost'],b['variable']],[a['predicted'][k] for k in ('cost','variable')])
            if b['feasible']:
                assert b['best']['net']<=a['predicted']['best']['net']+1.e-10
            projection[str(age)]=dict(**b,bins=np.c_[mass,dc,uc].tolist())
        a.update(active=len(d),openings=num,labels=len(s)*MAX)
    return dict(**out,metadata=dict(zip(('actor','head','center','table','risk','nets'),shared.pop())),
                cuts=CUTS,sources={PANELS[k][0]:PANELS[k][1] for k in STUDIES},
                blocks={str(k):[x.tolist() for x in a] for k,a in observed.items()})


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(collect(*map(Path,sys.argv[1:])),allow_nan=False,indent=1))

"""Load direct paired endpoints; audit all eligible rankings before computing any gains."""
import sys,json
from pathlib import Path
import numpy as np
import torch

from cycle_factor import FLAGS,RULES,columns
from cycle_fit import read,PREFIX,short
from cycle_rule import FULL,REF,POP,MAX,TIMES,lengths
from factor_analysis import paired
from fork_fit import PIN
from fork_head import load_frozen
from freeze_report import POLICY,NETS,LAW,RISK,sha

CODE='077c2a29695ff3ef7c5f6f987ac8db0d24068c25fa8cb2adb11db2465d7aa350'
FIRST='92106e930595e37be272a44ba4641b034da984e1934691cb51c0a77019846d45'
CATEGORIES=('both_success','one_failure','both_failed')


def classify(flags):
    """Separate successful, safety and timeout terminations from simulator flags."""
    assert flags.ndim==3 and flags.shape[1:]==(2,5)
    assert flags.dtype==np.bool_ and flags.any(2).all()
    bad=flags[:,:,:3].any(2)
    clean=flags[:,:,3]&~bad
    timeout=flags[:,:,4]&~bad&~clean
    assert np.all(clean.astype(int)+bad+timeout==1)
    return (~clean).sum(1),bad.sum(1),timeout.sum(1)


def reconstruct(p,tables,t,score=columns,positive=False):
    assert p['x'].shape==(FULL,294) and p['y'].shape==(FULL,2)
    assert p['active'].dtype==torch.bool and p['order'].dtype==torch.int64
    assert p['active'].shape==p['order'].shape==p['p'].shape==p['v'].shape==(FULL,)
    assert all(torch.isfinite(z).all() for z in p.values())
    assert torch.equal(p['order'].sort().values,torch.arange(FULL))
    assert torch.equal(lengths(tables[t],p['v'],p['p']),p['estimate'])
    assert p['y'][:,1].min()>=1 and p['y'][:,1].max()<=350
    test=score(p['origin'],p['y'])
    torch.testing.assert_close(test,p['grid'],atol=3.e-10 if positive else 0.,rtol=2.e-12)
    assert torch.equal(p['score'],p['grid'][:,-1])
    order=p['order'].numpy()
    active=p['active'].numpy()
    pool=order[2*REF:]
    ix=pool[active[pool]]
    k=min(MAX,len(ix))
    lists=[ix[:k]]
    for value in p['grid'].numpy().T:
        rank=ix[np.argsort(-value[ix],kind='stable')[:k]]
        lists.append(rank[value[rank]>0] if positive else rank)
    ids=np.unique(np.concatenate(lists))
    use=np.stack([np.isin(ids,row) for row in lists],axis=1)
    assert use.shape==(len(ids),5) and k<=len(ids)<=5*k<=REF
    assert use.any(1).all() and use[:,0].sum()==k
    assert np.array_equal(use.sum(0),[len(row) for row in lists])
    if not positive:
        assert (use.sum(0)==k).all()
    return len(ix),ids,order[REF:REF+len(ids)],use


def verify(r,info,tables,pilot,rules=RULES,score=columns,support=None):
    assert tuple(r['rules'])==rules and tuple(info['flags'])==FLAGS
    t=r['at']
    assert t==TIMES[r['index']%4]==info['age']
    p=info['panel']
    n,src,dst,use=reconstruct(p,tables,t,score,positive=support is not None)
    assert n==r['eligible']
    x=np.array(r['forks'],float).reshape(len(src),8)
    assert np.isfinite(x).all() and len(np.unique(x[:,:2]))==2*len(src)
    np.testing.assert_array_equal(use,np.asarray(r['members']).reshape(-1,5))
    for j,(name,v) in enumerate((('src',src),('dst',dst))):
        np.testing.assert_array_equal(v,x[:,j])
        np.testing.assert_array_equal(v,info[name].numpy())
    for name in ['x','p','estimate']:
        assert torch.equal(info[name],p[name][src])
    assert torch.equal(info['val'],p['v'][src])
    np.testing.assert_array_equal(x[:,3],p['origin'][src].numpy())
    np.testing.assert_array_equal(x[:,7],p['estimate'][src].numpy())
    np.testing.assert_array_equal(x[:,4:6],info['steps'].numpy())
    assert np.isin(x[:,2],np.arange(5)).all()
    assert ((x[:,4:6]>=1)&(x[:,4:6]<=350-t)).all()
    cat,safety,timeout=classify(info['terminal'].numpy())
    assert len(cat)==len(x) and np.all(safety+timeout==cat)
    if pilot:
        assert r['proof'] and r['proof'][0]['t']==0
        for v in r['proof']:
            assert 0<v['paths']<=REF+2*len(src) and v['full_gap']==0. and 0<=v['full_relative']<.001
    else:
        assert not r['proof']
    base=r['reference']
    assert base['count']==REF and 0<base['weight']<2.097*REF
    assert REF<=base['length']<=350*REF and np.isfinite(base['variance'])
    d=x[:,4:6].mean(1)
    g=x[:,6]
    a=np.r_[base['length']/REF,base['variance']/REF,d@use/POP,g@use/POP]
    assert a.shape==(12,)
    joint=np.c_[x[:,2:4],d,g,cat,safety,timeout,p['y'][src].numpy()]
    if support is not None:
        joint=np.c_[joint,support(joint)]
    return a,(joint,use,n)


def desc(items,rules=RULES):
    rows=np.concatenate([x for x,_,_ in items])
    masks=np.concatenate([m for _,m,_ in items])
    count=sum(min(n,MAX) for _,_,n in items)
    assert len(rows)==len(masks) and masks[:,0].sum()==count and (masks.sum(0)<=count).all()
    if rules==RULES:
        assert (masks.sum(0)==count).all()
    def totals(x):
        d=float(x[:,2].sum())
        g=float(x[:,3].sum())
        extra={}
        if x.shape[1]==12:
            extra=dict(cal_gain=float(x[:,9].sum()),cal_time=float(x[:,10].sum()),
                       thin=int((x[:,11]<32).sum()),empty=int((x[:,11]==0).sum()))
        return dict(**extra,n=len(x),d=d,g=g,per_step=g/d if d else None,
                    safety=int(x[:,5].sum()),timeout=int(x[:,6].sum()),
                    predicted=float(np.dot(x[:,1]**2,x[:,7])),time=float(x[:,8].sum()),
                    sum_weights=float(x[:,1].sum()))
    groups={}
    for j,key in enumerate(rules):
        z=rows[masks[:,j]]
        r=totals(z)
        by_end={v:totals(z[z[:,4]==k]) for k,v in enumerate(CATEGORIES)}
        by_task=[totals(z[z[:,0]==k]) for k in range(5)]
        for group in (list(by_end.values()),by_task):
            for v in ('n','g','d','safety','timeout')+tuple(k for k in ('cal_gain','cal_time','thin','empty') if k in r):
                np.testing.assert_allclose(sum(a[v] for a in group),r[v],atol=1.e-7,rtol=1.e-11)
        assert 2*by_end['both_failed']['n']+by_end['one_failure']['n']==r['safety']+r['timeout']
        groups[key]=dict(**r,end=by_end,task=by_task)
    n=masks.astype(int)
    return dict(workers=len(items),eligible=sum(i[2] for i in items),zero=sum(i[2]==0 for i in items),
                union=len(rows),max_union=max(len(i[0]) for i in items),intersections=(n.T@n).tolist(),
                per_group=count,groups=groups)

def review(jobs,centers,file,receipt,prior,pilot,*,rules=RULES,score=columns,support=None,
           code=CODE,version='fz12',prefix=5000,pricing=None,infer=paired):
    assert sha(centers)==PIN and sha(prior)==FIRST
    center=torch.load(centers,map_location='cpu',weights_only=True)
    result=json.loads(receipt.read_bytes())
    fitted=load_frozen(file,result['fit'],'cpu')
    assert (fitted['actor'],fitted['nets'],fitted['law'],fitted['risk'])==(POLICY,NETS,LAW,RISK)
    assert fitted['pin']==result['pin']==PIN
    prev=json.loads(prior.read_bytes())
    assert prev['head']==result['fit'] and prev['receipt']==sha(receipt)
    refs={v['random'] for v in center['raw']}|{d['rng'] for d in result['rows']}|{d['random'] for d in prev['raw']}
    assert len(refs)==288
    raw=[]
    groups={t:[] for t in TIMES}
    pair={t:[] for t in TIMES}
    errors=[]
    order=range(prefix+200,prefix+204) if pilot else range(prefix,prefix+64)
    for i in order:
        half='Pilot' if pilot else ('First' if i<prefix+32 else 'Second')
        folder=jobs/('FzJudge'+half+version)
        assert sha(folder/'freeze.sha')==code
        root=folder/PREFIX
        both=[]
        t=TIMES[i%4]
        for j in range(2):
            r,h=read(root,i,j,'judge')
            assert r['calibration']==PIN and r['material']==center['material'][j]
            assert r['head']==result['fit'] and r['random'] not in refs
            refs.add(r['random'])
            f=root/f'fit-{i}-{j}.pt'
            assert sha(f)==r['file']
            info=torch.load(f,map_location='cpu',weights_only=True)
            assert r.get('price')==pricing
            x,detail=verify(r,info,center['tables'],pilot,rules,score,support)
            errors.extend(a['full_relative'] for a in r['proof'])
            both.append(x)
            groups[t].append(detail)
            raw.append(dict(index=i,rank=j,sha=h,file=r['file'],random=r['random']))
        pair[t].append(np.mean(both,0))
    assert len(raw)==2*len(order)
    xs=np.stack([pair[t] for t in TIMES])
    assert xs.shape==(4,len(order)//4,12)
    totals={str(t):desc(groups[t],rules) for t in TIMES}
    totals['all']=desc([r for t in TIMES for r in groups[t]],rules)
    for s,summary in totals.items():
        avg=xs.mean((0,1)) if s=='all' else xs[TIMES.index(int(s))].mean(0)
        for j,k in enumerate(rules):
            for v,i in [('g',j+7),('d',j+2)]:
                np.testing.assert_allclose(avg[i]*summary['workers']*POP,summary['groups'][k][v])
    return dict(batches=len(order),pilot=pilot,source=code,version=version,policy=POLICY,risk=RISK,
                nets=NETS,table=LAW,fit=PIN,head=result['fit'],receipt=sha(receipt),history=FIRST,
                fit_summary=short(center),raw=raw,desc=totals,
                max_error=max(errors) if pilot else None,statistics=None if pilot else infer(xs))


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==7 and sys.argv[6] in ('pilot','formal')
    r=review(*map(Path,sys.argv[1:6]),pilot=sys.argv[6]=='pilot')
    print(json.dumps(r,sort_keys=True,indent=1,allow_nan=False))

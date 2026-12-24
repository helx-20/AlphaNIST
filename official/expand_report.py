"""Reconstruct nested winners using pre-action scores and the original shuffled order."""
from pathlib import Path
import numpy as np
import json,sys
import torch
from cycle_factor import FLAGS
from factor_report import classify,FIRST
from cycle_recheck import RULES,CAPS,COST
from cycle_price import CHECK
from price_pair import finish
from cycle_rule import FULL,REF,POP,TIMES,lengths
from cycle_fit import read,PREFIX
from fork_fit import PIN
from fork_head import load_frozen
from freeze_report import POLICY,LAW,NETS,RISK,sha
from expand_stats import analyze

CODE='ecd0010c527a7f65f922b4195edd80a0de43a312158ba9902fd47723ea9a5312'
FITTED='5406e5f6c51e495ad84f4f2f44bd293fb864b4ebdfaddc02a57ede61c95bf605'
SCHEMA=('1-24','25-48','49-96')


def ranks(panel,tables,t):
    order=panel['order']
    assert order.dtype==torch.int64 and torch.equal(order.sort().values,torch.arange(FULL))
    assert panel['active'].dtype==torch.bool
    assert panel['v'].shape==panel['p'].shape==panel['active'].shape==(FULL,)
    assert panel['x'].shape==(FULL,294) and panel['y'].shape==(FULL,2)
    assert panel['grid'].shape==(FULL,2) and panel['score'].shape==(FULL,)
    assert all(v.isfinite().all() for v in panel.values())
    assert torch.equal(lengths(tables[t],panel['v'],panel['p']),panel['estimate'])
    assert panel['y'][:,1].min()>=1 and panel['y'][:,1].max()<=350
    assert panel['origin'].min()>0 and panel['origin'].max()<2.097
    w=panel['origin'].double().numpy()
    z=panel['y'].numpy()
    score=z[:,0]*w**2/np.maximum(8.,z[:,1])
    np.testing.assert_allclose(score,panel['score'].numpy(),rtol=2.e-12,atol=0.)
    assert torch.equal(panel['grid'][:,1],panel['score'])
    net=z[:,0]*w**2-COST*z[:,1]
    np.testing.assert_allclose(panel['grid'][:,0].numpy(),net,rtol=2.e-12,atol=3.e-10)
    ids=order[2*REF:].numpy()
    pool=ids[panel['active'].numpy()[ids]]
    pick=pool[np.argsort(-panel['score'].numpy()[pool],kind='stable')[:CAPS[-1]]]
    cost=panel['grid'][:,0].numpy()
    extra=pool[np.argsort(-cost[pool],kind='stable')[:24]]
    extra=extra[cost[extra]>0.]
    src=np.r_[np.sort(pick),np.setdiff1d(extra,pick)]
    assert len(src)<=min(len(pool),120)
    assert len(src)==len(np.union1d(pick,extra))
    dst=order[REF:REF+len(src)].numpy()
    members=np.stack([np.isin(src,pick[:q]) for q in CAPS]+[np.isin(src,extra)],1)
    return len(pool),src,dst,members


def verify(r,f,tables,pilot):
    assert r['price']==CHECK and tuple(r['rules'])==RULES and tuple(f['flags'])==FLAGS
    t=TIMES[r['index']%4]
    assert t==r['at']==f['age']
    p=f['panel']
    n,src,dst,use=ranks(p,tables,t)
    assert r['eligible']==n
    x=np.array(r['forks'],float).reshape(-1,8)
    assert len(x)==len(src) and use[:,2].sum()==min(n,CAPS[-1]) and np.isfinite(x).all() and len(np.unique(x[:,:2]))==2*len(src)
    np.testing.assert_array_equal(use,np.array(r['members'],int).reshape(-1,len(RULES)))
    for k,v in enumerate((src,dst)):
        np.testing.assert_array_equal(x[:,k],v)
        np.testing.assert_array_equal(f[('src','dst')[k]],v)
    for key in ('x','p','estimate'):
        assert torch.equal(f[key],p[key][src])
    assert torch.equal(f['val'],p['v'][src])
    np.testing.assert_array_equal(x[:,3],p['origin'][src])
    np.testing.assert_array_equal(x[:,7],p['estimate'][src])
    np.testing.assert_array_equal(x[:,4:6],f['steps'].numpy())
    assert np.isin(x[:,2],np.arange(5)).all()
    assert ((x[:,4:6]>=1)&(x[:,4:6]<=350-t)).all()
    fail,safety,timeout=classify(f['terminal'].numpy())
    assert len(fail)==len(src) and (safety+timeout==fail).all()
    if pilot:
        assert r['proof'] and r['proof'][0]['t']==0
        for z in r['proof']:
            assert 0<z['paths']<=REF+2*len(src) and z['full_gap']==0. and 0<=z['full_relative']<.001
    else:
        assert not r['proof']
    q=r['reference']
    a=r['linear']
    assert q['count']==REF and 0<q['weight']<2.097*REF and REF<=q['length']<=350*REF
    assert 0<a['lo']<=a['hi']<=1.e8 and a['policy']==POLICY and len(a['gains'])==len(x)
    d=x[:,4:6].mean(1)
    raw=x[:,6]
    lin=np.array(a['gains'])
    def vector(which):
        mask=use[:,which]
        stats=np.r_[q['length']/REF,q['variance']/REF,a['reference']/REF,d@mask/POP,raw@mask/POP,lin@mask/POP]
        assert stats.shape==(12,) and np.isfinite(stats).all()
        return stats
    members=np.diff(use[:,:3].astype(int),axis=1,prepend=0)
    assert np.isin(members,[0,1]).all() and np.array_equal(members.sum(1),use[:,2])
    assert use.any(1).all() and not use[min(n,CAPS[-1]):,:3].any()
    details=np.c_[x[:,2],d,raw,lin,fail,safety,timeout]
    return (vector([0,1,2]),[details[v.astype(bool)] for v in members.T],(a['lo'],a['hi']),
            vector([0,1,3]),(details,use[:,[0,1,3]]))


def summary(items):
    def totals(x):
        return dict(n=len(x),d=float(x[:,1].sum()),raw=float(x[:,2].sum()),linear=float(x[:,3].sum()),
                    safety=int(x[:,5].sum()),timeout=int(x[:,6].sum()))
    out={}
    for i,name in enumerate(SCHEMA):
        y=np.concatenate([x[i] for x in items])
        z=out[name]=totals(y)
        z['task']=[totals(y[y[:,0]==k]) for k in range(5)]
        z['failure_count']=[totals(y[y[:,4]==k]) for k in range(3)]
        assert sum(k*t['n'] for k,t in enumerate(z['failure_count']))==z['safety']+z['timeout']
    return out


def run(jobs,centers,file,receipt,prior,mode):
    assert mode in ('pilot','formal') and sha(file)==FITTED and sha(centers)==PIN and sha(prior)==FIRST
    center=torch.load(centers,map_location='cpu',weights_only=True)
    ptr=json.loads(receipt.read_bytes())
    parent=json.loads(prior.read_bytes())
    assert parent['head']==ptr['fit']==FITTED and parent['receipt']==sha(receipt)
    fixed=load_frozen(file,FITTED,'cpu')
    assert (fixed['actor'],fixed['law'],fixed['risk'],fixed['nets'],fixed['pin'])==(POLICY,LAW,RISK,NETS,PIN)
    seen={r['random'] for r in center['raw']}|{r['random'] for r in parent['raw']}|{r['rng'] for r in ptr['rows']}
    assert len(seen)==288
    scales=set()
    values=[]
    controls=[]
    bytime={str(t):[] for t in TIMES}
    records=[]
    pilot=mode=='pilot'
    errors=[]
    pools={str(t):[] for t in TIMES}
    for part,start,num in ([('Pilot',8910,4)] if pilot else [('First',8000,128),('Second',8128,128)]):
        tag='FzJudge'+part+'fz17'
        j=jobs/tag
        log=jobs.parent/'NIST-official'
        assert sha(j/'freeze.sha')==CODE and (log/(tag+'.out')).read_text().endswith('DONE\n')
        lines=(log/(tag+'.log')).read_text()
        cards={'Pilot':'0 1','First':'0 1','Second':'6 7'}[part]
        assert 'HOST_RUN '+tag+' '+cards+' 2b21af59b17d7dd645db68b61eb457d396cfbf9f ' in lines
        assert lines.count('FROZEN_END ')==2 and lines.count('FROZEN_BLOCK ')==2*num
        assert 'SOLVER_FAULT' not in lines
        root=j/PREFIX
        for pattern in ('fit-*.pt','block-*.json'):
            assert len(list(root.glob(pattern)))==2*num
        for i in range(start,start+num):
            both=[]
            extra=[]
            for rank in (0,1):
                r,h=read(root,i,rank,'judge')
                assert r['calibration']==PIN and r['material']==center['material'][rank]
                assert r['head']==FITTED and r['random'] not in seen
                seen.add(r['random'])
                f=root/f'fit-{i}-{rank}.pt'
                assert sha(f)==r['file']
                a=torch.load(f,map_location='cpu',weights_only=True)
                measure,parts,sig,comparison,detail=verify(r,a,center['tables'],pilot)
                both.append(measure)
                extra.append(comparison)
                bytime[str(TIMES[i%4])].append(detail)
                scales.add(sig)
                errors.extend(q['full_relative'] for q in r['proof'])
                records.append(dict(index=i,rank=rank,sha=h,file=r['file'],rng=r['random'],eligible=r['eligible']))
                pools[str(TIMES[i%4])].append(parts)
            values.append(np.mean(both,0))
            controls.append(np.mean(extra,0))
    assert len(scales)==1
    a=np.stack(values)
    packed=a.reshape(1,1,4,12) if pilot else a.reshape(2,32,4,12).transpose(0,2,1,3)
    desc={k:summary(x) for k,x in pools.items()}
    desc['all']=summary([z for x in pools.values() for z in x])
    for key,field in [('d',3),('raw',6),('linear',9)]:
        z=np.cumsum([desc['all'][name][key] for name in SCHEMA])/(len(records)*POP)
        np.testing.assert_allclose(a.mean(0)[field:field+3],z,rtol=1.e-10)
    np.testing.assert_array_equal(np.array(controls)[:,[0,1,2,3,4,6,7,9,10]],
                                  a[:,[0,1,2,3,4,6,7,9,10]])
    return dict(comparison=finish(bytime,controls,pilot),price=COST,version=CODE,policy=POLICY,center=PIN,head=FITTED,fit=sha(receipt),
                mode=mode,n=len(a),max_error=max(errors) if pilot else None,scales=next(iter(scales)),
                source=records,by_age=desc,measure=a.tolist(),stats=None if pilot else analyze(packed))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-1]),sys.argv[-1]),indent=1,allow_nan=False))

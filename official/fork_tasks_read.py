"""Frozen paired paths. Recheck the pre-action lists, measure task allocation and audit unselected strata."""
from pathlib import Path
import json
import numpy as np
import torch
from cycle_fit import read,PREFIX
from cycle_rule import FULL,REF,MAX,TIMES
from early_choice import AGES,PRICE
from early_evidence import inspect,outcome,TASKS
from freeze_report import sha

PANELS={
  12:('factor','d9fae1d908885f029a4ba99c5dc698d07cb429974af2777a003c08112a1aff33',5000,32),
  14:('net','973b51ddd0a1ec506ebd31c221dafd0eb73a8f490db670a9b89dc0b1e997238b',7000,32),
  17:('expand','dd0ef513e50afee2005b84e8123e8dbb66d664e358b9dfb8cda5bf5157351d76',8000,128),
  18:('early','8e7279fb309ce6fc32aa634cce1cef92cd5a88a996d6f436ce3225bba97a0197',9000,128)}
ARMS={12:('random',None,'joint'),14:('random','raw','ratio'),17:(None,'price24','top24'),18:('random','price','ratio')}
LABELS=('random','price','ratio')
COLS=('task','w','d','pred_d','raw','pred_raw','adam','disagree','failed','safety',
      *LABELS,'top','middle','bottom','positive','eligible','unselected','outer','suffix')


def fractions(scores,values):
    """Share the exact top 10% and top 50% mass across ties, independently of random nominations."""
    assert scores.ndim==values.ndim==1 and len(scores) and np.isfinite(scores).all()
    a=np.sort(scores)
    left=np.searchsorted(a,values,'left')
    right=np.searchsorted(a,values,'right')
    assert np.all(right>left)
    first=len(a)-right
    prob=lambda x:np.clip((x*len(a)-first)/(right-left),0.,1.)
    q,r=prob(.1),prob(.5)
    return np.c_[q,r-q,1.-r]


def selection(pool,src,net,ratio,rules,used,version):
    assert len(pool)>=MAX and np.unique(pool).size==len(pool)
    assert np.isin(src,pool).all() and np.unique(src).size==len(src)
    tops=[]
    for value in (net,ratio):
        top=pool[np.argsort(-value[pool],kind='stable')[:MAX]]
        tops.append(top)
    top=tops[0][net[tops[0]]>0.]
    out=np.zeros((len(src),3),bool)
    for j,(name,t) in enumerate(zip(ARMS[version],[pool[:MAX],top,tops[1]])):
        if name is None:
            continue
        ix=rules.index(name)
        out[:,j]=np.isin(src,t)
        assert out[:,j].sum()==len(t)
        np.testing.assert_array_equal(used[:,ix],out[:,j])
    return out,~np.isin(src,top)


def unit(r,f,v):
    age=r['at']
    assert age==(AGES if v==18 else TIMES)[r['index']%4]==f['age']
    p=f['panel']
    order=p['order'].numpy()
    assert np.array_equal(np.sort(order),np.arange(FULL)) and p['active'].dtype==torch.bool
    pool=order[2*REF:]
    pool=pool[p['active'].numpy()[pool]]
    assert len(pool)==r['eligible']
    x=np.array(r['forks'],dtype=float).reshape(-1,8)
    assert np.isfinite(x).all() and np.isin(x[:,2],np.arange(5)).all()
    for j,k in enumerate(('src','dst')):
        np.testing.assert_array_equal(x[:,j],f[k])
    src=f['src'].numpy()
    np.testing.assert_array_equal(f['dst'],order[REF:REF+len(src)])
    w=p['origin'].double().numpy()
    np.testing.assert_array_equal(x[:,3],w[src])
    np.testing.assert_array_equal(x[:,4:6],f['steps'])
    assert np.all((x[:,4:6]>=1)&(x[:,4:6]<=350-age))
    h,d=p['pred' if v==18 else 'y'].double().numpy().T
    assert np.all((w>0)&(w<2.097)&(d>=1)&(d<=350)&(h>0))
    pred=w**2*h
    net=pred-PRICE*d
    ratio=pred/np.maximum(d,8.)
    assert np.isfinite(net).all()
    use,miss=selection(pool,src,net,ratio,r['rules'],np.asarray(r['members']),v)
    bands=fractions(net[pool],net[src])
    ties=fractions(net[pool],net[pool])
    np.testing.assert_allclose(ties.sum(0),len(pool)*np.array([.1,.4,.5]),rtol=1.e-11)
    assert np.isfinite(bands).all()
    y=outcome(f['terminal'].numpy())
    fail=y!=0
    q=r['reference']
    assert q['count']==REF and REF<=q['length']<=350*REF
    base=[q['length'],q['variance'],0.]
    adam=np.zeros(len(x))
    if v==18:
        pair=inspect(r,f,False)
        adam=pair['g'][:,1,0]
        base[2]=r['credit']['adam']['reference']
    if v==17:
        adam=r['linear']['gains']
        base[2]=r['linear']['reference']
        assert r['linear']['policy']==r['actor']
    suffix=pair['g'][:,0,1] if v==18 else x[:,6]
    outer=(np.asarray(r['members'])[:,2].astype(bool)&miss) if v==17 else np.zeros(len(x))
    if v==17:
        assert r['rules'][2]=='top96' and (outer|use[:,1]).all()
    data=np.c_[x[:,2:4],x[:,4:6].mean(1),d[src],x[:,6],pred[src],adam,fail[:,0]!=fail[:,1],
               fail.sum(1),(y==1).sum(1),use,bands,net[src]>0,np.full(len(x),len(pool)),miss,outer,suffix]
    assert len(data)==len(src) and data.shape[1]==len(COLS) and np.isfinite(data).all()
    known=np.zeros((6,3,2))
    known[5,:,0]=ties.sum(0)
    known[5,:,1]=ties.T@(net[pool]/PRICE)
    if v==18:
        task=p['task'].numpy()[pool]
        for j in range(5):
            z=task==j
            known[j,:,0]=ties[z].sum(0)
            known[j,:,1]=ties[z].T@(net[pool[z]]/PRICE)
        np.testing.assert_allclose(known[:5,:,0].sum(),len(pool))
        np.testing.assert_allclose(known[:5,:,1].sum(),net[pool].sum()/PRICE,rtol=1.e-11,atol=1.e-8)
    return np.array(base)/REF,data,known


def load(jobs,root):
    seen=set()
    same=set()
    panels={}
    for v,(name,pin,start,n) in PANELS.items():
        doc=root/(name+'76formal.json')
        assert sha(doc)==pin
        rec=json.loads(doc.read_bytes())
        records=rec[{12:'raw',14:'raw',17:'source',18:'records'}[v]]
        lut={(r['index'],r['rank']):r for r in records}
        n_ids=(4 if v==18 else 2)*n
        assert len(lut)==len(records)==2*n_ids
        if v==18:
            assert tuple(rec['tasks'])==TASKS and rec['price']==PRICE
        groups={}
        for i in range(start,start+n_ids):
            part=('First','Second','Third','Fourth')[(i-start)//n]
            path=jobs/('FzJudge'+part+'fz'+str(v))/PREFIX
            batch=[]
            for rank in (0,1):
                e=lut[i,rank]
                r,h=read(path,i,rank,'judge')
                f=path/f'fit-{i}-{rank}.pt'
                assert sha(f)==e['file']==r['file'] and e['sha']==h
                assert r['random']==e.get('rng',e.get('random')) and r['random'] not in seen
                seen.add(r['random'])
                same.add((r['actor'],r['head'],r['calibration'],r['table'],r['risk'],r['nets']))
                assert r['head']==rec['head'] and r['actor']==rec['policy']
                batch.append(unit(r,torch.load(f,map_location='cpu',weights_only=True),v))
            groups.setdefault(r['at'],[]).append((np.mean([a for a,_,_ in batch],0),
                np.vstack([x for _,x,_ in batch]),sum(k for _,_,k in batch)))
        assert len(groups)==4 and all(len(g)==n_ids//4 for g in groups.values())
        panels[name]=groups
    assert len(seen)==1792 and len(same)==1
    return panels,dict(zip(('actor','head','center','table','risk','nets'),same.pop()))

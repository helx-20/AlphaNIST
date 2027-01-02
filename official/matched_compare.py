"""Paired success differences at the three endpoints of zero-entropy continuation."""
import sys,json,hashlib
import numpy as np
from pathlib import Path
from bridge_stats import groups,summary,diff,intervals,draw_by_task

PRIOR=('fnhz114','fcjz114','ffjz114')
SEEDS=(8741,2454000,2454100,2454200,2454300)
CARDS=('j2','j3','j0','j1','j2')
RUNS={114:PRIOR}
for j,t in enumerate((116,118,120,121)):
    RUNS[t]=tuple(s+'ez'+'abcd'[j]+str(min(120,t)) for s in 'ncf')
RNG=146377


def version(k,kind):
    return k+'_'+kind


def layout(tag):
    if tag=='all':
        return (116,118,120,121)
    t=int(tag)
    assert t in (116,118,120)
    return (t,)


def comparisons(tag):
    pairs=[]
    def add(k,i,x='',z=None):
        y='base' if not x else version(x,z or i)
        pairs.append((version(k,i),y))
    for t in layout(tag):
        n,c,f=RUNS[t]
        if t==121:
            for k,p,r in zip(RUNS[t],PRIOR,RUNS[120],strict=True):
                add(k,'high')
                add(k,'high',r)
                add(k,'high',r,'new')
                add(k,'high',p)
            continue
        for k,p in zip(RUNS[t],PRIOR,strict=True):
            for i in ('high','new'):
                add(k,i)
                add(k,i,p)
            add(k,'high',k,'new')
        for i in ('high','new'):
            add(c,i,n)
            add(f,i,c)
    if tag=='all':
        for a,b in zip(RUNS[120],RUNS[116],strict=True):
            for i in ('high','new'):
                add(a,i,b)
    assert len(set(pairs))==len(pairs)==(75 if tag=='all' else 19)
    return pairs


def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(root,repo,tag,hashes):
    p=root/'reference-base.npz'
    assert h(p)==hashes['base']
    with np.load(p,allow_pickle=False) as z:
        keys=[json.loads(z[f'm{i}'].item()) for i in range(2,7)]
        ss=groups(np.stack([z[f's{i}'] for i in range(2,7)]))
        ys=groups(np.stack([z[f'y{i}'] for i in range(2,7)]))
    n=sum(len(np.unique(x)) for u in ss for x in u)
    assert n==37530 and summary(ys)['counts']==[102120,224,56]
    data={'base':ys}
    assert set(hashes)=={'base'}|{k for t in (114,*layout(tag)) for k in RUNS[t]}
    for t in (114,*layout(tag)):
        for j,k in enumerate(RUNS[t]):
            f=repo/(('bridge' if t==114 else 'gate')+k+'.json')
            p=root/('compare-'+k+'.npz')
            assert [h(f),h(p)]==hashes[k]
            d=json.loads(f.read_bytes())
            assert d['name']==k and d['records']['test']['old']==keys
            if t==121:
                other=json.loads((repo/('gate'+RUNS[120][j]+'.json')).read_bytes())
                assert d['model']==other['model'] and d['records']['test']['new']==other['records']['test']['new']
            with np.load(p,allow_pickle=False) as z:
                assert z['parent'].item()==h(f)
                assert np.array_equal(ss,groups(np.stack([z['s'+str(i)] for i in range(5)])))
                for code in (('high',) if t==121 else ('high','new')):
                    val=groups(z[code])
                    assert np.isin(val,[0,1,2]).all() and val.shape==ss.shape
                    assert summary(val)==d['test']['groups'][code]
                    for r,b,seed,card in zip(d['records']['test'][code],keys,SEEDS,CARDS,strict=True):
                        assert r['initial']==b['initial'] and r['spec']['card']==card and r['spec']['seed']==seed
                        assert r['spec']['new']==d['model'] and r['spec']['code']==code
                        assert r['spec']['risk']==d['risk'] and r['spec']['factor']==.4
                    data[version(k,code)]=val
    return data,ss


def compute(tag,d,slots,reps=5000):
    pairs=comparisons(tag)
    names=[a+'-'+b for a,b in pairs]
    m=np.stack([(d[a]==0).astype(np.int8)-(d[b]==0) for a,b in pairs],axis=-1)
    exact=m.mean((0,1,2))*100
    sims=draw_by_task(m,slots,reps,RNG).mean(0)
    z=intervals(dict(zip(names,exact)),dict(zip(names,sims.T)),names)
    for key,(a,b) in zip(names,pairs,strict=True):
        r=diff(d[b],d[a])
        assert abs(r['net']-z['items'][key]['pp']*(slots.size/100))<1.e-7
        z['items'][key].update(r)
    return dict(tag=tag,stats=z,summary={k:summary(v) for k,v in d.items()},
                seed=RNG,draws=reps,distinct=sum(len(np.unique(x)) for a in slots for x in a),trials=int(slots.size))


def main():
    root,repo,tag,path=sys.argv[1:5]
    ids=json.load(sys.stdin)
    d,s=load(Path(root),Path(repo),tag,ids)
    report=compute(tag,d,s)
    raw=json.dumps(dict(report,hashes=ids),ensure_ascii=False,sort_keys=True,allow_nan=False,indent=1)+'\n'
    p=Path(path)
    if not p.exists():
        with p.open('x') as f:f.write(raw)
    assert p.read_text()==raw
    print(h(p),report['stats']['family'],report['stats']['critical'])


if __name__=='__main__':main()

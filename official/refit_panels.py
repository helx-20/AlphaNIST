"""Load each signed pair once, bind the input tape to both released manifests and verify price ranks."""
import json
from pathlib import Path
from collections import Counter
import torch
from freeze_report import sha,POLICY,NETS,LAW,RISK
from cycle_fit import PREFIX,read
from fork_head import load_frozen
from refit_head import BATCHES,SOURCES,OLD,CUTOFF,PRICE,fields

PIN='9c55b6ca729859b10dc0597165796f34fd5cbe1611cee9216b5f6c353f2103be'
AGES=((32,64,96,128),(8,16,24,32))
NAMES=('expand','early')
KEYS=('source','records')
PARTS=('First','Second','Third','Fourth')


def labels(r,k):
    assert k in (0,1)
    x=torch.tensor(r['forks'],dtype=torch.double).reshape(-1,8)
    assert torch.isfinite(x).all() and (x[:,3]>0).all() and (x[:,3]<2.097).all()
    assert (x[:,4:6]>=1).all() and (x[:,4:6]<=350-r['at']).all()
    if k:
        a=r['credit']['raw']
        assert tuple(a['columns'])==('full','suffix','prefix','cross')
        parts=torch.tensor(a['values'],dtype=torch.double).reshape(len(x),4)
        assert torch.isfinite(parts).all()
        torch.testing.assert_close(x[:,6],parts[:,0],atol=1.e-8,rtol=1.e-10)
        assert ((parts[:,0]-parts[:,1:].sum(1)).abs()<=1.01e-10*(1+parts.abs().sum(1))).all()
        assert r['at']<32 or not parts[:,2:].any()
        raw=parts[:,1]
    else:
        assert r['at']%32==0
        raw=x[:,6]
    return x,torch.stack((raw/x[:,3].square(),x[:,4:6].mean(1)),1)


def top(pool,score):
    assert pool.ndim==score.ndim==1 and torch.isfinite(score).all()
    ranks=pool[score[pool].argsort(stable=True,descending=True)]
    edge=bool(len(ranks)>24 and score[ranks[23]]==score[ranks[24]])
    return ranks[:24][score[ranks[:24]]>0],edge


def price_count(pool,score,selected,observed):
    ix,tie=top(pool,score)
    return Counter(cap=min(24,len(pool)),used=len(ix),blocked=min(24,len(pool))-len(ix),
                   clamped=int(len(pool)<24),ties=int(tie),overlap=int(torch.isin(ix,selected).sum()),
                   missing=int((~torch.isin(ix,observed)).sum()))


def panel(r,f,k):
    x,y=labels(r,k)
    a=r['at']
    p=f['panel']
    assert a==f['age']==AGES[k][r['index']%4] and r['price']==(PRICE if k else
        'd5cf225f13e9f940c26a443e09e258a1bc4f2865c598cab7ea78ca42759a677f')
    assert r['rules']==(['random','ratio','price','binary','unweighted'] if k else
                        ['top24','top48','top96','price24'])
    n=len(y)
    src=f['src']
    assert n==len(src)==len(src.unique()) and src.dtype==torch.long
    assert torch.equal(src,x[:,0]) and torch.equal(f['dst'],x[:,1])
    assert torch.equal(p['origin'][src],x[:,3]) and torch.equal(f['steps'],x[:,4:6])
    assert torch.equal(p['v'][src],f['val']) and torch.equal(p['x'][src],f['x'])
    ids=p['order']
    assert torch.equal(ids.sort().values,torch.arange(4096)) and p['active'].dtype==torch.bool
    pool=ids[256:][p['active'][ids[256:]]]
    assert len(pool)==r['eligible'] and torch.isin(src,pool).all()
    pred=p['pred' if k else 'y']
    orig=p['grid'][:,k]
    torch.testing.assert_close(orig,pred[:,0]*p['origin'].double().square()-PRICE*pred[:,1],
                                rtol=3.e-12,atol=3.e-10)
    chosen,_=top(pool,orig)
    use=torch.tensor(r['members'],dtype=torch.bool).reshape(n,5 if k else 4)
    mask=use[:,2 if k else 3]
    rand=use[:,0] if k else torch.zeros_like(mask)
    assert torch.equal(src[mask].sort().values,chosen.sort().values)
    if k:
        assert torch.equal(src[rand].sort().values,pool[:24].sort().values)
    assert use.any(1).all() and torch.isfinite(y).all()
    return y,x[:,3],mask,rand,orig,pred,pool,chosen


def sources(base):
    prev=load_frozen(base/'forkhead76.pt',OLD,'cpu')
    assert (prev['actor'],prev['nets'],prev['law'],prev['risk'],prev['pin'])==(POLICY,NETS,LAW,RISK,PIN)
    docs=[]
    common=set()
    for k,(name,key,source,(start,end)) in enumerate(zip(NAMES,KEYS,SOURCES,BATCHES,strict=True)):
        path=base/(name+'76formal.json')
        assert sha(path)==source
        doc=json.loads(path.read_bytes())
        assert doc['mode']=='formal' and (doc['head'],doc['center'],doc['policy'])==(OLD,PIN,POLICY)
        assert [(r['index'],r['rank']) for r in doc[key]]==[(i,j) for i in range(start,end) for j in range(2)]
        new={r['rng'] for r in doc[key]}
        assert len(new)==2*(end-start) and not (new&common)
        common|=new
        docs.append(doc)
    return prev,docs


def iterate(jobs,docs,valid=None,small=False):
    for k,(start,end) in enumerate(BATCHES):
        count=0
        doc=docs[k]
        for j in range((end-start)//128):
            tag='FzJudge'+PARTS[j]+'fz'+str(17+k)
            path=jobs/tag
            root=path/PREFIX
            assert sha(path/'freeze.sha')==doc['version']
            for i in range(start+j*128,start+(j+1)*128):
                if valid is not None and (i>=CUTOFF[k])!=valid:
                    continue
                if small and i%64>=4:
                    continue
                for rank in range(2):
                    record=doc[KEYS[k]][2*(i-start)+rank]
                    r,h=read(root,i,rank,'judge')
                    assert r['head']==OLD and r['calibration']==PIN and r['random']==record['rng']
                    assert h==record['sha'] and r['eligible']==record['eligible']
                    f=root/f'fit-{i}-{rank}.pt'
                    assert sha(f)==r['file']==record['file']
                    data=torch.load(f,weights_only=True,map_location='cpu')
                    yield k,i,rank,r,data,panel(r,data,k)
                    count+=1
        expect=((end-start) if valid is None else (end-CUTOFF[k] if valid else CUTOFF[k]-start))
        assert count==2*expect//(16 if small else 1)


def collect(jobs,old,docs,small=False):
    rows=[]
    for k,i,j,r,f,(y,w,*_) in iterate(jobs,docs,small=small):
        n=len(w)
        if n:
            age=torch.full((n,),r['at'])
            u=fields(old['model'],f['x'],f['val'],age)
            rows.append((u,y,torch.full((n,),i>=CUTOFF[k]),torch.full((n,),k),age))
    return tuple(torch.cat(z) for z in zip(*rows,strict=True))

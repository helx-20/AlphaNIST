"""Independent one-direction diagnostic on the two archived, uncentered actor ledgers."""
from pathlib import Path
import json
import sys
from hashlib import sha256
import torch
import numpy as np

PINS={"ten":["6bff38867623ad53eb26a625754bd7cb60598df2eb969bec9c45953909a5c9d0","ecc043a0ee5790043e360c241e63984feb9787505412838a457ea444ed8ae984"],"slot":["b708cbcd1d6186c3c642b93bc17b75c044690e518298833554dc92c64fa3cde0","92b5f70065d52bf758db241d421dc5806f548d19a0b403f6b9232a4d27ae03a7"]}
NAMES=('success','failure','total')
SEED,REPS=8210001,10000


def sha(path):
    with path.open('rb') as f:
        d=sha256()
        while buf:=f.read(4<<20):
            d.update(buf)
    return d.hexdigest()


def checked(path,pin):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==pin
    return json.loads(raw)


def source(work,law):
    p,f=PINS[law]
    archive=checked(work/('mirror'+law+'76formal.json'),p)
    desc=checked(work/('failure'+law+'81formal.json'),f)
    assert desc['mirror']==p and desc['table']==law and desc['mode']=='formal'
    assert desc['labels']==['success','safety','timeout'] and desc['fields'][0]=='n'
    assert len(archive['records'])==192 and len(desc['rows'])==96
    return archive['records'],desc


def verify(z,rows):
    n=sum(int(b[0]) for b in rows)
    assert z.shape[0]==3 and z.dtype==np.float64 and np.isfinite(z).all() and n>0
    return n


def batches(folder,items,desc,start):
    for i,b in enumerate(desc['rows']):
        number=start+i
        assert number==b['index']
        data=None
        sizes=np.zeros(3,np.int64)
        for r in range(2):
            rec=items[2*i+r]
            assert rec['index']==number and rec['rank']==r
            path=folder/f'fit-{number}-{r}.pt'
            assert sha(path)==rec['file']
            block=torch.load(path,map_location='cpu',weights_only=True)
            obs=block['failure']
            y=obs['vectors'].numpy()
            code=obs['code'].numpy()
            assert len(code)==rec['reference'] and len(code)==len(block['reference']['slot'])
            assert np.all((code>=0)&(code<3)) and y.shape[0]==3 and y.dtype==np.float64
            sizes+=np.bincount(code,minlength=3)
            if data is None:data=y.copy()
            else:data+=y
            del y,obs,block
        np.testing.assert_array_equal(sizes,[a[0] for a in b['counts']])
        yield number,verify(data,b['counts']),data


def axis(x):
    a=np.linalg.norm(x)
    assert a>0. and np.isfinite(a)
    return x/a


def project(x,d):
    z=x@d
    return np.array([z[0],z[1]+z[2],z.sum()])


def statistics(n,y):
    assert n.shape==(96,) and y.shape==(96,3)
    assert (n>0).all() and np.isfinite(y).all()
    np.testing.assert_allclose(y[:,0]+y[:,1],y[:,2],atol=1.e-10)
    est=y.sum(0)/n.sum()
    idx=np.random.default_rng(SEED).integers(0,len(n),(REPS,len(n)))
    v=y[idx].sum(1)/n[idx].sum(1)[:,None]
    se=v.std(0,ddof=1)
    assert (se>0.).all()
    crit=np.quantile(np.max(np.abs(v-est)/se,axis=1),.95)
    delta=crit*se
    return dict(critical=crit,items={k:dict(value=x,se=s,joint=[x-h,x+h])
            for k,x,s,h in zip(NAMES,est,se,delta,strict=True)})


def run(jobs,work):
    seen=set()
    ledger={}
    keys=None
    fixed=None
    for law,ver,start in (('ten',41,27100),('slot',42,28100)):
        items,desc=source(work,law)
        frozen=(desc['policy'],desc['center'])
        if fixed is not None: assert fixed==frozen
        fixed=frozen
        for t in items:
            assert t['initial'] not in seen
            seen.add(t['initial'])
        folder=jobs/f'FzJudgeFirstfz{ver}/data/target20/search/SearchGrowplainS74U36'
        diag=np.zeros((3,3))
        total=None
        sizes=[]
        p=[]
        for index,n,x in batches(folder,items,desc,start):
            if total is None:total=x.copy()
            else:total+=x
            diag+=x@x.T
            sizes.append(n)
            if law=='slot':
                assert keys is not None
                p.append(project(x,keys))
        g=total@total.T
        # Rebuild both within-batch and all-batch Gram matrices in the original frame.
        old=desc['cross']
        assert old['order'][0]=='raw' and old['variants'][0]=='original'
        for k,a in [('full',g),('diagonal',diag)]:
            np.testing.assert_allclose(a,old[k][0][0],rtol=1.e-10,atol=1.e-6)
        n=sum(sizes)
        assert n==old['roots'] and len(sizes)==96
        ledger[law]=dict(roots=n,gram=g.tolist(),diagonal=diag.tolist())
        if law=='ten':
            keys=axis(total[0])
            np.testing.assert_allclose(keys@keys,1.,atol=1.e-10)
        else:
            p=np.stack(p)
            np.testing.assert_allclose(p.sum(0),project(total,keys),rtol=1.e-10,atol=1.e-6)
            ledger[law].update(by_batch=p.tolist(),sizes=sizes)
    return dict(pins=PINS,initials=len(seen),policy=fixed[0],seeds=SEED,reps=REPS,order=NAMES,
                ledger=ledger,**statistics(np.array(sizes),p))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=1,allow_nan=False))

"""Validate fixed-quota comparative variances against the training ledger."""
import sys,json,hashlib
from pathlib import Path
import torch
import numpy as np

C=4096*32
METRICS=['actor','scale','scale4','mu4','failure','advantage']
METHODS=['base','scale4','both','mu4']
POINT=(1,10,20,30,40)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def validate(r,d):
    f=np.asarray(r['counts'])
    assert f.shape==(20,) and f.sum()==C and min(f)>=0 and f@np.arange(1,21)==C*20//d
    v=np.array(r['variance'])
    b=np.array(r['border'])
    e=np.array(r['energy'])
    assert v.shape==(4,5,6) and b.shape==v.shape[1:] and e.shape==(6,)
    assert np.isfinite(v).all() and (b>=0).all() and np.all(b<=v+1.e-17) and np.max(v[:,3])<1.e-17
    assert np.all(v<=20./19*v[0]*(1+1.e-4)+1.e-17) and np.max(r['error'])<1.e-4
    for method,k in [(1,2),(3,3)]:
        assert np.all(v[method,:,k]<=v[0,:,k]*(1+1.e-8)+1.e-17)
    return f,e,v


def pack(root,home,u):
    assert u in (8,40)
    name='CleanRowsgsjGrowplainS96U'+str(u)
    folder=root/'target20'/'search'/name
    inst=[i for i in POINT if i<=u]
    log=(home/(name+'.log')).read_text().splitlines()
    sig=[r.split()[1:] for r in log if r.startswith('STRATA ')]
    assert len(sig)==2*len(inst)
    cards=[]
    for rank in range(2):
        seed=910096+rank
        p=folder/f'global-{seed-910000}.pt'
        x=torch.load(p,map_location='cpu',weights_only=True)
        assert x['tick']==u*32 and x['ranks']==2 and x['stats'].shape==(u,75)
        rows=[]
        for i in inst:
            f=folder/f'strata-{seed}-{i}.json'
            z=json.loads(f.read_bytes())
            assert z['update']==i and z['seed']==seed and z['fields']==METRICS
            assert [str(seed),str(i),str(C)] in sig
            ledger=x['stats'][i-1].numpy()
            assert z['methods']==METHODS and set(z['values'])=={'4','8','16'}
            for d in (4,8,16):
                counts,energy,var=validate(z['values'][str(d)],d)
                if d==4:
                    assert np.array_equal(counts,ledger[:20])
                    np.testing.assert_allclose([energy[0],energy[4]],[ledger[67],ledger[20:40].sum()],rtol=2.e-8)
                else:np.testing.assert_allclose(energy,fixed,rtol=2.e-8)
                fixed=energy
            rows.append(dict(source=sha(f),**z))
        cards.append(dict(ledger=sha(p),rows=rows))
    return dict(name=name,updates=u,cards=cards,metrics=METRICS,checks=inst,methods=METHODS)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(pack(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])),allow_nan=False))

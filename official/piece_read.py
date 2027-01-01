"""Read per-card diagnostics and reconcile the mixed 1/4 layout with the live 20-update ledger."""
import sys,json,hashlib
from pathlib import Path
import torch
import numpy as np

C=4096*32
METRICS=['actor','scale','joint4','failure','advantage']
CHOICE=('row','adv32','mix32','scale10')
POINT=(1,20,40,60,80,100,120,140,160,180,200)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def validate(z,d,q):
    f=np.asarray(z['bins'])
    assert f.shape==(20,) and f.sum()==C and min(f)>=0 and f@np.arange(1,21)==C*20//d
    a=np.array([z[k] for k in ['uniform','shuffled','shift','total_energy','squared_sum','full_energy']])
    assert a.shape==(6,5) and np.isfinite(a).all()
    # Only the nuisance diagnostic (sum of standardized advantages)^2 has near-zero
    # cancellation when reconstructed as 400 signed class products. Never change any entry.
    assert np.delete(a.ravel(),4*5+4).min()>=-1.e-11
    assert a[4,4]>=-np.finfo(np.float64).eps*C*a[3,4]
    v,h,s,e,m,b=a
    assert (s<=h+1.e-13).all() and (b<=e+1.e-8).all() and e[0]>=e[1]>=e[2]
    np.testing.assert_allclose(v,(d-1)*(e-m/C)/(C*(C-1)),atol=1.e-14,rtol=1.e-10)
    np.testing.assert_allclose([e[3],m[3]],[q['failures'],q['failures']**2],atol=1.e-8)
    r=np.asarray(q['average_scale_gradient'])
    assert r.shape==(8,) and np.isfinite(r).all()
    np.testing.assert_allclose(m[1:3]/C**2,[r@r,r[3]**2],atol=1.e-13,rtol=1.e-8)
    return v,h,s,e,m,b


def pack(root,home,u):
    assert u in (8,200)
    name='CleanRowsgspGrowplainS96U'+str(u)
    folder=root/'target20'/'search'/name
    inst=[i for i in POINT if i<=u]
    log=(home/(name+'.log')).read_text().splitlines()
    sig=[r.split()[1:] for r in log if r.startswith('PIECE_SCORES ')]
    assert len(sig)==2*len(inst)
    cards=[]
    for rank in range(2):
        seed=910096+rank
        p=folder/f'global-{seed-910000}.pt'
        x=torch.load(p,map_location='cpu',weights_only=True)
        assert x['tick']==u*32 and x['ranks']==2 and x['stats'].shape==(u,75)
        rows=[]
        for i in inst:
            f=folder/f'piece-{seed}-{i}.json'
            z=json.loads(f.read_bytes())
            assert z['update']==i and z['seed']==seed and z['fields']==METRICS
            assert [str(seed),str(i),str(C),str(z['failures'])] in sig
            assert set(z['items'])=={w+str(d) for w in CHOICE for d in (4,8)}
            ledger=x['stats'][i-1].numpy()
            assert z['failures']==ledger[20:40].sum()
            base=None
            for key,y in z['items'].items():
                d=int(key[-1])
                v,h,s,e,m,b=validate(y,d,z)
                if base is None:base=(e,m,v/(d-1))
                np.testing.assert_allclose(e,base[0],atol=1.e-10,rtol=1.e-8)
                np.testing.assert_allclose(m,base[1],atol=1.e-7,rtol=2.1e-4)
                np.testing.assert_allclose(v/(d-1),base[2],atol=1.e-12,rtol=2.e-5)
                if key=='mix324':
                    assert np.array_equal(y['bins'],ledger[:20])
                    np.testing.assert_allclose([e[0],b[0],b[3]],[ledger[67],ledger[68],ledger[39]],rtol=1.e-8)
                    assert ledger[60]-1.e-7<=v[0]<=ledger[61]+1.e-7 and h[0]<=ledger[62]+1.e-7
            rows.append(dict(source=sha(f),**z))
        cards.append(dict(ledger=sha(p),rows=rows))
    return dict(name=name,updates=u,cards=cards,metrics=METRICS,checks=inst)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(pack(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])),allow_nan=False))

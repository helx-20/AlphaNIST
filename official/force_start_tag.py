"""Unfiltered denominators by task and reset type for the geometry comparison."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from force_forward import PINS,WEIGHTS,load_future,OLD,FORCE
from force_pick import collect,labels
from force_pick import BANK,HISTORY,signature,fingerprint,probability,allocation,digest
from fresh_read import checked

TOUCH='886adf2788c29e617e7fcf66d7c31376ec2b2b75fb1649126845d05c9215560b'
PREV='894de9b6afd1081ffe2c43a0e30e3fbbf28450860c2d1238f2d48bca2457319f'


def by_cell(c,x):
    assert c.shape==(len(x),) and np.all((c>=0)&(c<35)) and np.isfinite(x).all()
    t=np.stack([x[c==i].sum(0) for i in range(35)])
    np.testing.assert_allclose(t.sum(0),x.sum(0),rtol=1.e-10,atol=1.e-9)
    return t.tolist()


def run(root):
    f=Path('forceStart105.json')
    assert digest(f)==PREV
    stats=json.loads(f.read_bytes())
    assert stats['bank']==BANK
    a,c,x=collect(root,80)
    b,d,y=collect(root,84)
    assert np.array_equal(c,d) and b['previous']==a['actor']
    assert np.bincount(c).tolist()==stats['sizes'] and signature(c)==stats['cells']
    old=x+y
    task=c%5
    risk=checked(root/b['job']/'risk-128000.pt',b['risk'])['scores']
    assert fingerprint([risk])==b['scores']
    laws=dict(equal=.2/np.bincount(task)[task])
    signatures={}
    for m,k,p,h in [('M','M','dense97mildbag.json',OLD),('C','C','force105starts.json',FORCE),
                    ('B','two_five','touch105starts.json',TOUCH)]:
        path=Path(p)
        assert digest(path)==h
        info=json.loads(path.read_bytes())
        copies=allocation(task,old,WEIGHTS[k])
        assert copies.tolist()==info['copies']
        u,q=probability(task,risk.numpy(),copies)
        assert fingerprint([torch.from_numpy(u),torch.from_numpy(q)])==info['table']
        signatures[m]=dict(file=p,sha=h,table=info['table'])
        laws[m]=q
    out={}
    for k in PINS:
        z=load_future(root,k,c)
        n,fail=z[:,1:3].T
        first,early,later,safety,timeout=labels(z).T
        assert (n>1).all()
        wins=n-fail
        values=np.stack([n,wins,first,early,later,safety,timeout],1)
        assert np.array_equal(values[:,1:].sum(1),n)
        assert values.sum(0)[[0,2,3,1]].tolist()==[stats['counts'][str(k)][j] for j in (0,2,3,4)]
        freq=values[:,1:]/n[:,None]
        pair=early*wins/(n*(n-1))
        frequencies=np.column_stack([freq,pair])
        out[k]=dict(by_cell=by_cell(c,values),
                    contribution={m:by_cell(c,v[:,None]*frequencies) for m,v in laws.items()})
    return dict(history=HISTORY,bank=BANK,previous=PREV,future=PINS,signatures=signatures,
                cells=stats['sizes'],tags=stats['tags'],tasks=stats['tasks'],
                mass={m:by_cell(c,v) for m,v in laws.items()},columns=['complete','success','first',
                    'two_five','later','other_safety','timeout'],last_rate='two_five_then_success',
                windows=out)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])/'target20'/'search'),allow_nan=False,indent=2))

"""Check stale input classification independently of threshold outcomes."""
import numpy as np
import torch
from entry_review import expected,input_row,compare,FIELDS,LANES


def run():
    n=LANES
    a=np.zeros((n,8),np.float32)
    a[:,:7]=.5
    a[::2,7]=-1
    p=np.zeros((n,9),np.float32)
    x=expected(p,a)
    assert (x[:,:6]==.01).all() and (x[:,6]==.1).all()
    assert (x[::2,7:]==0).all() and (x[1::2,7:]==.04).all()
    y={'n':4,'inputs':{k:torch.from_numpy(x.copy()) for k in FIELDS}}
    z=input_row(y,a,p)
    assert (z['error']==0).all()
    for wrong in (0,1,3,5,8):
        try:
            input_row(dict(y,n=wrong),a,p)
        except AssertionError:
            continue
        raise AssertionError(wrong)
    z.update(target=p.copy(),task=np.arange(n)%5,relative=p.copy(),warm=p.copy(),seed_action=a,
             prior=np.zeros(n,bool),y=np.zeros((n,6),bool))
    rng=np.random.default_rng(241)
    for run in range(80):
        b={k:v.copy() for k,v in z.items()}
        changes=rng.integers(2,size=(n,8)).astype(bool)
        for j,k in enumerate(['target',*FIELDS,'relative','warm']):
            b[k][changes[:,j],0]+=1
        b['y'][:,2]=changes[:,7]
        report=compare(z,b)
        assert report['stale']==changes[:,0].sum()
        assert report['any']==sum(any(r[1:5]) for r in changes)
        assert report['flip_stale_equal']==sum(r[7] and r[0] and not any(r[1:5]) for r in changes)
    print('target formula, first write and',80*n,'paired comparisons passed')


if __name__=='__main__':
    run()

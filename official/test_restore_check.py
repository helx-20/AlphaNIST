"""Exhaust six outcomes on four passes; check clustering, live denominators and material errors."""
import numpy as np
from itertools import product
import torch,sys
from pathlib import Path
import restore_check as a


def reject(f):
    try:f()
    except AssertionError:return
    raise AssertionError('expected rejection')


def main():
    torch.set_num_threads(1)
    root=Path(sys.argv[1])
    assert a.digest(a.BASE/'restore_mu.py')==a.SCAN and a.digest(a.BASE/'ease_check.py')==a.CHECK
    y=np.asarray(list(product(range(6),repeat=4)),np.int8)
    z=dict(out=y,sid=np.arange(len(y)))
    x,c,w=a.observations(z)
    for i,row in enumerate(y):
        A,B,C,D=[int(t==0) for t in row]
        assert w[i]==(abs(A-B)+abs(C-D))/2
        assert c[i]==(abs(A-C)+abs(A-D)+abs(B-C)+abs(B-D))/4
        assert x[i,4]==((A-C)*(B-D)+(A-D)*(B-C))/2
        assert x[i,0]==(C+D-A-B)/2
        assert x[i,3]==np.dot([t in (1,5) for t in row],[-.5,-.5,.5,.5])
    r=a.panel(z,np.ones(len(y),bool))
    assert (r['counts']==216).all() and (r['cross']==144).all()
    for p,q in product([0,.1,.5,.75,1],repeat=2):
        s=0
        for row in product(range(2),repeat=4):
            u=np.array(row)
            prob=np.array([p,p,q,q])
            obs=a.observations(dict(out=u[None],sid=[1]))[0][0,4]
            s+=obs*np.where(u==0,prob,1-prob).prod()
        assert abs(s-(p-q)**2)<1.e-11
    rng=np.random.default_rng(731)
    task=np.tile(np.arange(5).repeat(8),5)
    sid=np.repeat(np.arange(5)*8192,40)+np.tile(np.arange(5).repeat(8)*1000,5)+np.tile([0,0,1,1,1,2,3,4],25)
    z=dict(out=rng.integers(0,6,(len(sid),4)),sid=sid,task=task)
    sums,layers=a.compact(z)
    assert len(sums)==125 and len(np.unique(layers))==25
    stat=a.boot(sums,layers,n=100)
    pred=a.observations(z)[0]
    for i,k in enumerate(a.KEY):
        point=pred[:,i].mean() if i<5 else pred[task==i-5,0].mean()
        assert abs(stat['items'][k]['pp']-100*point)<1.e-10
    bad=sums.copy()
    bad[0,0]+=1
    reject(lambda:a.boot(bad,layers,100))
    z,_=a.prior(root,torch)
    old=torch.load(root/'case120ease'/'pilotb.pt' if (root/'case120ease'/'pilotb.pt').exists() else root/'case120ease'/'pilota.pt',map_location='cpu',weights_only=True,mmap=True)
    s=old['rows'][0]
    n=s['length']
    v=dict(length=n,friction=s['friction'].clone(),live=(n[:,None]>torch.arange(375)).sum(0),
           mismatch=torch.zeros(375,2,2,dtype=torch.long),path=s['path'])
    a.verify_exposure(v,z,0)
    reject(lambda:a.verify_exposure(v,z,2))
    v['friction'][:,[13,12],0]=z
    a.verify_exposure(v,z,2)
    v['live'][22]+=1
    reject(lambda:a.verify_exposure(v,z,2))
    v['live'][22]-=1
    v['mismatch'][4,1,0]=1
    reject(lambda:a.verify_exposure(v,z,2))
    v['mismatch'].zero_()
    v['friction'][0,4,1]=.25
    reject(lambda:a.verify_exposure(v,z,2))
    print('1296 outcomes, 25 squared differences, 25 layers and archival mutations verified')


if __name__=='__main__':main()

"""The uniform-control random stream must match. Its actual slots should differ."""
from copy import deepcopy

import torch

from catalog_pairs import context,common,SEEDS,STEPS,OFFICIAL,METHODS,SIZE,WIDTH,FLAT,RISK,DIVISOR,schedule


def example(n):
    data={}
    for m in METHODS:
        flat=m=='flatplain'
        r=dict(start=OFFICIAL,updates=n,solver_faults=0,total={'steps':STEPS*n},
               arm='tree' if DIVISOR[m] else 'control',entropy=.006,initial_lr=.00005,model={'sha':m})
        r['reference']=dict(bank=1,sha=2,model=3,inputs=4,size=SIZE,mean_score=5,table=FLAT if flat else RISK)
        r['schedule']=dict(open=n,closed=0,change_before=n+54001)
        r['history']=dict(method=m,denominator=DIVISOR[m],classifier_fixed=True,
                          updates=[{'tick':v} for v in schedule(m,n)])
        r['ranks']=[dict(seed=s,versions=schedule(m,n),material='shared',stream=str(s),
                         batch0=flat,initial=flat,branches=bool(DIVISOR[m])) for s in SEEDS]
        data[m]=r
    return data


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('inconsistent run accepted')


def test():
    for n in (36,5000):
        a=example(n)
        context(n,a)
        for key in ('initial','stream','material','seed','batch0'):
            d=deepcopy(a)
            d['histlight']['ranks'][1][key]=None
            reject(lambda:context(n,d))
        d=deepcopy(a)
        d['flatplain']['reference']['table']=RISK
        reject(lambda:context(n,d))
    base=torch.ones(SIZE,dtype=torch.float64)/SIZE
    first=torch.arange(WIDTH)
    uniforms=torch.arange(2*WIDTH,dtype=torch.float64)/(2*WIDTH)
    rows={}
    for m in METHODS:
        r=torch.arange(2*WIDTH)
        if m=='flatplain':
            r+=1
        elif m=='histtree':
            r[WIDTH:]+=1
        q=base.clone()
        if m!='flatplain':
            q[0]*=1.5
            q[1]*=.5
        rows[m]=dict(p=base,q=q,first=r[:WIDTH],draw_summary=dict(
            uniforms=uniforms.clone(),resets=torch.stack([r,r],1)))
    assert common(rows,WIDTH)==2*WIDTH
    reject(lambda:common(rows,WIDTH+1))
    rows['flatplain']['draw_summary']['uniforms'][-1]=0
    reject(lambda:common(rows,WIDTH))


if __name__=='__main__':
    test()
    print('PASS catalog pair checks')

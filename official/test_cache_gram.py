"""Check compact products and reject mismatched recovery receipts."""
import numpy as np
import torch
from cache_gram import cross,base,TABLES,COIN,N,STEPS


def fixture():
    i=982000
    seed=97000000+20*i+1
    v=dict(mode='MR',index=i,rank=1,ticks=STEPS,seed=seed,table=TABLES[1],count=[0,26000,25400,560,40],
           starts=26000+N,slots=21000,loaded='a'*64,prefix=16384,coin=COIN+seed,
           from_warm=22,from_batch=7,available=57,left=1,valid=11245,
           recovery=dict(width=239,back_to_regular=20,entered=28,count=29,offset_sum=333,max_error=1e-6))
    v.update({k:'b'*64 for k in ('initial','initial_slots','material','action','first_rng','resets','events')})
    origin=dict(frozen=v['loaded'],ticks=v['prefix'],material=v['material'],recovery=dict(width=239))
    def check(x):
        base(x,i,1,STEPS,'MR',origin)
    check(v)
    cases=[dict(loaded='c'*64),dict(coin=v['coin']-1),dict(seed=v['seed']+20),dict(from_warm=23),
           dict(prefix=0),dict(material='c'*64),dict(available=25),dict(left=0),dict(valid=-1),
           dict(table=TABLES[0]),dict(index=981990),dict(mode='M'),dict(starts=N)]
    for k,x in (('width',240),('count',28),('entered',27),('max_error',1e-4),('offset_sum',1)):
        cases.append(dict(recovery={**v['recovery'],k:x}))
    for changes in cases:
        try:
            check({**v,**changes})
        except AssertionError:
            continue
        raise AssertionError(changes)
    print('Rejected mismatched receipts',len(cases))


def test():
    x=np.random.default_rng(982).normal(size=(11,3,2,37))
    res=list(cross(torch.from_numpy(x)))
    for j,q in enumerate(res):
        np.testing.assert_allclose(q['self'],np.einsum('abk,ack->abc',x[j],x[j]))
        np.testing.assert_allclose(q['other'],np.einsum('abk,nack->abc',x[j],np.delete(x,j,axis=0)),
                                   atol=1.e-11)
    print('Asymmetric batch products match explicit ordered pairs')


if __name__=='__main__':
    test()
    fixture()

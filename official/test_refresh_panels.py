from copy import deepcopy

import torch

from refresh_fit import top
from refresh_panels import change,ranked,remaining
from refresh_training import blocks,reconciled
from test_seed_selection import reject


def panel():
    task=torch.arange(5).repeat_interleave(121)
    y=(torch.arange(len(task))%3).long()
    weight=torch.tensor([.25,.5,1.,4/3,1.],dtype=torch.float64).repeat(121)
    score=torch.ones_like(weight)
    a=ranked(score,task,weight)
    q=top(score,y,weight,task)
    assert ((a>=0)&(a<=weight)).all() and ((a>0)&(a<weight)).any()
    for k in range(5):
        i=torch.where(task==k)[0]
        assert a[i[0]]>0 and a[i[-1]]==0
        assert abs(a[i].sum().item()-q[k]['mass'])<1.e-8
        assert abs(a[i][y[i]==1].sum().item()-q[k]['hit'])<1.e-8
    b=ranked(torch.arange(len(task)),task,weight)
    m=torch.zeros((len(task),8),dtype=torch.int32)
    m[:,5]=y
    shift=change(a,b,m)
    assert all(r['kept']==0 for r in shift.values())
    assert abs(sum(r['added'] for r in shift.values())-a.sum().item())<1.e-6
    z=torch.zeros((8,8),dtype=torch.int32)
    z[:,3]=torch.tensor([1,2,6,7,8,26,27,350])
    z[:,4]=torch.tensor([0,0,0,0,1,1,1,349])
    v=remaining(z)
    assert [int(r.sum()) for r in v.values()]==[2,2,3,1,7,2,4,1,3]
    assert all(sum(int(v[k][j]) for k in list(v)[:4])==1 for j in range(8))
    z[0,4]=1
    reject(lambda:remaining(z))


def accounts():
    train=dict(paths=9,roots=8,classes=[6,1,2])
    held=dict(paths=4,roots=4,classes=[1,2,1])
    tasks=[dict(task=j,mass=1.,hit=.5,unsafe=2.) for j in range(5)]
    stats=dict(coverage=.25,top_rate=.5,tasks=tasks)
    sources=[dict(rank=i,train=train,held=held) for i in range(2)]
    ppo=[dict(rank=i,seed=i,held=4,checked=13,copies=1,failures=6,safety=3,coverage='proof') for i in range(2)]
    a=dict(summary=dict(sources=sources,before=stats,after=stats),ppo=ppo)
    t=dict(ranks=[dict(seed=i,coverage='proof') for i in range(2)])
    assert reconciled(a,t)['train']==dict(paths=18,roots=16,safety=2,timeout=4)
    for k in ('rank','seed','held','checked','copies','failures','safety','coverage'):
        f=deepcopy(a)
        f['ppo'][0][k]=-1
        reject(lambda:reconciled(f,t))
    u=262144000
    r=dict(steps=u,done=100,failed=20,safety=15,timeout=5,
           coefficients=dict(any=dict(root_ess=19)),task_counts=[[u//5,20,16,3,16]]*5)
    summary=dict(intervals=[dict(end=i*1000,**r) for i in range(2,7)],
                 total={k:5*r[k] for k in ('steps','done','failed','safety','timeout')},
                 trace=[dict(updates=i*200,actions=u//5,sha=str(i),prefix_copies=3,
                             over_cap=1,arm=.2,grip=1.) for i in range(6,31)])
    v=blocks(summary)
    assert v['first']['steps']==2*u and v['post']['failed']==80 and v['second']['safety']==30
    assert [z['end'] for z in v['intervals']]==[55000,56000,57000,58000,59000]
    assert v['intervals'][0]['model']=='10' and v['intervals'][4]['model']=='30'
    summary['intervals'][0]['timeout']=0
    reject(lambda:blocks(summary))


if __name__=='__main__':
    panel()
    accounts()
    print('REFRESH_PANELS_OK')

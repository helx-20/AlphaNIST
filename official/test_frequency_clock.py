"""Counterexamples for the cost, version-boundary and common-draw checks."""
from copy import deepcopy

import torch
import frequency_clock as c


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError(fn.__name__)


def test_clock():
    rows=[]
    for i in range(1,81):
        if i==40:
            rows.extend(['FLOW_FIT 1280','FLOW_READY 0 1280','FLOW_READY 1 1280'])
        rows+=['Learning iteration %d/64081'%(64000+i),
               'Iteration time: 20.10s' if i==40 else 'Iteration time: 2.30s']
    d=c.clock(rows,[1280],80)
    assert d['excess']==17.8 and d['seconds']==201.8 and d['events'][0]['iteration']==64040
    reject(c.clock,rows[:-1],[1280],80)
    reject(c.clock,rows,[640],80)
    reject(c.clock,[s for s in rows if not s.startswith('FLOW_READY 1')],[1280],80)
    bad=list(rows)
    bad.insert(0,bad.pop(bad.index('FLOW_FIT 1280')))
    reject(c.clock,bad,[1280],80)


def test_actions():
    rows=[]
    for s in c.SEEDS:
        digests=[f'{i:064x}' for i in range(33)]
        rows.append(dict(seed=s,before=digests[:-1],after=digests[1:],actions=digests[1:],update=digests[-1]))
    v=deepcopy(rows)
    v[1]['actions'][15]='f'*64
    a,b=c.action_match(rows,v)
    assert a['before']['same']==32 and b['actions']==dict(same=31,first_difference=16)
    v[1]['before'][15]='f'*64
    reject(c.action_match,rows,v)


def test_draws():
    original=(c.WIDTH,c.SIZE)
    try:
        c.WIDTH,c.SIZE=2,4
        u=torch.tensor([.5,0.,.125,.25,.375,.75,.99],dtype=torch.float64)
        q=torch.tensor([[.25]*4,[.625,.125,.125,.125]],dtype=torch.float64)
        slots=torch.tensor([2,0,0,1,0,2,3],dtype=torch.int32)
        at=torch.tensor([0,1,2,32000*2,32001*2,32001*2+1,32002*2],dtype=torch.int32)
        per=torch.tensor([[2,1,1,0],[1,0,1,1]],dtype=torch.int64)
        d=dict(seed=760070,total=7,uniforms=u,resets=torch.stack([at,slots],1),versions=q,
               tick=32002,after=[32000],reset_offset=[4],per_version=per)
        args=(70,[32000],32002,q[0])
        v,ids,t,b=c.tape(d,*args)
        assert v.tolist()==u.tolist() and b==[4] and torch.equal(ids,slots)
        reject(c.tape,dict(d,reset_offset=[3]),*args)
        other=deepcopy(d)
        other['resets'][3,1]=0
        reject(c.tape,other,*args)
        x=dict(u=v,ids=ids,at=t,n=4,prior='first',record='full')
        y=deepcopy(x)
        y['ids'][4]=2
        y['at'][3]-=1
        assert c.paired(x,y)['same_tick']==3
        y['ids'][3]=0
        reject(c.paired,x,y)
        y=deepcopy(x)
        y['u'][-1]=.96
        reject(c.paired,x,y)
        y=deepcopy(x)
        y['n']=3
        assert c.paired(x,y)['common_first']==3
    finally:
        c.WIDTH,c.SIZE=original


if __name__=='__main__':
    test_clock()
    test_actions()
    test_draws()
    print('log chronology, action signatures, draw versions, ties and truncation passed')

"""Exercise all gates using synthetic repeated sources and both metric scales."""
import json
from copy import deepcopy
import numpy as np
import torch
from sequence_note import CODE,PIN,FITTED,POLICY,RISK,LAW,FIT_LOG,NETS,FIRST,PLANS,POP,phases,check,article
from test_sequence_evidence import unit
from sequence_stats import aggregate,summarize
from sequence_evidence import vector


def fixture(e,pilot=False):
    base=unit(e)
    n=4 if pilot else 384
    rng=np.random.default_rng(7694+e)
    records=[]
    units=[]
    count=base['use'].sum(0).tolist()
    m=len(count)
    for j in range(2*n):
        data=dict(base,base=base['base']*rng.uniform(.9,1.1,3),
                  vec=base['vec']*[1,*rng.uniform(.9,1.1,2)])
        units.append(data)
        records.append(dict(rank=j%2,index=(10900 if pilot else 10000)+j//2,sha=str(j),file='f'+str(j),
                            rng='t'+str(j),counts=count,union=len(data['age']),candidates=POP,gpu=j%8))
    x=np.stack([vector(q) for q in units]).reshape(n,2,-1).mean(1)
    doc=dict(mode='pilot' if pilot else 'formal',count=n,arms=PLANS[:m],early=e,times=phases(e),
             decision=('0' if pilot else '8')*64,version=CODE,policy=POLICY,center=PIN,head=FITTED,
             risk=RISK,table=LAW,fit=FIT_LOG,nets=NETS,prior=FIRST,max_gap=.0002 if pilot else None,
             stats=None if pilot else summarize(x.reshape(3,128,-1)),measure=x.tolist(),
             records=records,detail=aggregate(units,e))
    return json.loads(json.dumps(doc,allow_nan=False))


def reject(d,mutate):
    q=deepcopy(d)
    mutate(q)
    try:
        check(q,False)
    except AssertionError:
        return
    raise AssertionError('accepted damaged accounting')


if __name__=='__main__':
    torch.set_num_threads(2)
    check(fixture(8,True),True)
    for age in (0,16):
        q=fixture(age)
        assert len(check(q,False))==768
        s=article(q)
        assert ('提前 E − 倾斜 B' in s)==bool(age)
        assert '2,605,056' in s and '倾斜 B − 均分 A' in s and '− 不分裂' in s
        assert '同时选中' in s and '百分比' in s and 'RJ45' in s
        reject(q,lambda x:x['records'][1].update(rng='t0'))
        reject(q,lambda x:x['detail']['changes']['tilt_minus_even']['movement'][0].__setitem__(2,0))
        reject(q,lambda x:x['detail']['schedules']['even']['by_task'][0].update(n=0))
        reject(q,lambda x:x['stats'].update(seed=1))
        print(q['arms'],q['stats']['family'],len(s))
    print('Both plans, three plans, enrollment, cross-time and cross-task totals and interval families OK')

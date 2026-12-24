"""Repeated-slot comparisons, change relative to 65k, incorrect schedules and labels."""
from copy import deepcopy
import numpy as np

from frequency_source import check,name_at,PARENTS,TRAIN,BANKS
from frequency_report import plan,linked,score,device


def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('bad evidence accepted')


def test():
    names,rules,labels=plan(69000)
    assert names[0:2]==['freq65','moreplain65'] and len(names)==10 and len(rules)==9
    assert rules['shift69']==dict(freq69=1,moreplain69=-1,freq65=-1,moreplain65=1)
    assert len(labels)==5 and labels[-1]=='difference69'
    reject(name_at,64000)
    reject(plan,69500)
    src={}
    for i,m in enumerate(names):
        age=int(m[-2:])*1000
        assert [device(m,k) for k in BANKS]==[0,0,1,0,1]
        step=32000 if i%2==0 else 64000
        v=dict(age=age,sha=m,method='growplain',arm='control',stem='SearchFrequentplainS70U5000',
               code=TRAIN,solver_faults=0,parent=PARENTS['growplain']['actor'],ticks=(age-64000)*32,
               first=['u','v'],initial=['a','b'],pilot=m[:-2],
               entropy_on=min(age,68000)-64000,entropy_off=max(0,age-68000),
               changes=[dict(at=t) for t in range(step,min(128000,(age-64000)*32)+1,step)])
        src[m]=v
        if not i%2:
            check(v,m,age)
            for k,val in [('solver_faults',1),('parent','unknown'),('code','other'),
                          ('stem','SearchGrowplainS70U5000'),('changes',v['changes'][:-1])]:
                reject(check,dict(v,**{k:val}),m,age)
            reject(check,v,'moreplain'+m[-2:],age)
    linked(src,69000)
    for k,val in [('parent','other'),('pilot','other'),('entropy_off',0),('first',[]),
                  ('changes',src['moreplain69']['changes']),('sha','freq67')]:
        other=deepcopy(src)
        other['freq69'][k]=val
        reject(linked,other,69000)
    rng=np.random.default_rng(501)
    shape=(5,5,4096)
    ids=rng.integers(0,150,size=shape)
    values={}
    for m in names:
        y=rng.integers(0,7,size=shape)
        values[m]=dict(clean=y>1,timeout=y==0,safety=y==1,by100=y>3)
    z=score(values,ids,69000,100)
    assert z['simultaneous']['labels']==labels
    for label,d in z['pairs']['clean'].items():
        assert d['net']==sum(c*int(values[m]['clean'].sum()) for m,c in rules[label].items())


if __name__=='__main__':
    test()
    print('1k versus 2k cadence: paired scores and invalid schedules passed')

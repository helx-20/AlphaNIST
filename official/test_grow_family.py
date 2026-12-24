"""Boundary, partial lineage, unit and repeated-slot checks on terminal-weight accounting."""
import numpy as np
from grow_family import buckets,factors,summarize,combine


def fixture():
    when=np.array([0,200,650,651,1000,225,1950,91,77,2000])
    # Two distinct roots share a slot. One incomplete family has two failed leaves and two active.
    where=np.repeat([0,1,2,3,4,6],[1,1,2,3,1,2])
    slot=np.array([0,1,1,1,3,3,3,4,4,2])
    natural=np.array([1,1,2,3,4,0,2,1,2,0])
    erased=np.arange(len(when))==5
    pending=np.array([0,0,0,0,0,0,2,0,0,1])
    weight=np.array([1.,4/3,.5,.5,.5,.25,.25,.25,.25,.25],np.float32).astype(float)
    row=dict(when=when,where=where,slots=slot,slot=slot[where],birth=when[where],
             terminal=when[where]+20,normalized=weight*.8,weight=weight,safety=np.ones(len(where),int))
    return row,(natural,erased,pending)


def run(row,ends):
    return summarize(row,ends,factors(np.ones(len(row['where'])),row['weight']),np.arange(5),1000,2000)


def reject(change):
    row,ends=fixture()
    change(row,ends)
    try:
        run(row,ends)
    except AssertionError:
        return
    raise AssertionError('accepted invalid replay')


if __name__=='__main__':
    assert buckets(np.array([0,650,651,999,1000,1650,1651,2000]),1000,2000).tolist()==[0,0,1,1,2,2,3,3]
    z=run(*fixture())
    a=z['families']
    assert a['extra'].sum((0,1)).tolist()==[0,0,3,0,1]
    assert a['n'].sum((0,1)).tolist()==[1,1,2,1,1] and a['success'].sum()==3
    assert a['extra'].sum((1,2)).tolist()==[1,2,0,1]
    assert a['n'][0,1,2]==a['n'][1,1,2]==1
    assert z['forks']['n'].sum()==5 and z['forks']['open'].sum()==1
    assert z['terminal']['n'].sum((0,1)).tolist()==[5,3,1,1]
    assert z['terminal']['light'].sum()==5
    assert np.sum(combine([z,z])['families']['paths'])==20
    reject(lambda x,e:x['weight'].__setitem__(0,.99))
    reject(lambda x,e:x['weight'].__setitem__(3,.25))
    reject(lambda x,e:x['weight'].__setitem__(7,1.))
    reject(lambda x,e:x['slot'].__setitem__(3,0))
    reject(lambda x,e:e[2].__setitem__(2,1))
    reject(lambda x,e:e[1].__setitem__(6,True))
    reject(lambda x,e:e[0].__setitem__(2,1))
    print('PASS terminal family attribution')

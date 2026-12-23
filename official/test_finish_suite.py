"""Check sign conventions, clustered contrasts, and cancellation under shared bootstrap indices."""
from copy import deepcopy
import numpy as np
from finish_suite import check_group,effects,ORDER,ORIGINS,PRIMARY,PAIRS,OUTCOMES
from test_finish_build import rejects


def test():
    slots=np.tile(np.arange(24)//2,(5,5,1))
    control=np.zeros_like(slots)
    control[...,:4]=[1,1,2,2]
    reset=np.zeros_like(slots)
    reset[...,:2]=[1,2]
    split=np.zeros_like(slots)
    split[...,:3]=[2,2,2]
    panel={}
    for key,y in zip(ORDER,(control,reset,split,reset,control,reset),strict=True):
        panel[key]=(y,np.where(y==2,375,92))
    d=effects(panel,slots,300)
    assert tuple(d['primary'])==PRIMARY and len(PRIMARY)==4
    assert d['joint_half_width']>0
    observed=d['contrasts']
    for origin,cases in zip((*ORIGINS,'mean'),
                            (((2,1,1),(-1,1,-2),(1,2,-1)),((-2,-1,-1),(2,1,1),(0,0,0)),
                             ((0,0,0),(.5,1,-.5),(.5,1,-.5))),strict=True):
        for key,case in zip(PAIRS,cases,strict=True):
            label=origin+'_'+key
            for quantity,value in zip(OUTCOMES,case,strict=True):
                v=observed[label][quantity]
                assert v['net']==25*value and v['by_task']==v['by_bank']==[5*value]*5
                assert abs(v['pp']-100*value/24)<1.e-9
                assert ('joint' in v)==(label in PRIMARY and quantity=='clean')
                assert ('wins' in v)==(origin!='mean' and quantity=='clean')
    assert observed['mean_reset']['clean']['interval']==[0.,0.]
    assert observed['growplain_reset']['clean']['interval'][0]<observed['growplain_reset']['clean']['interval'][1]
    a=dict(arm='control',first=[['a','u'],['b','u']],table='u',ratio='w',initial='u',sha='a',
           code=1,start=1,source=1,anchors=1,classifier=1,risk=1,age=1)
    b=dict(a,first=[['a','q'],['b','q']],table='q',ratio='v',initial='b',sha='b')
    c=dict(b,arm='tree',sha='c')
    check_group([a,b,c])
    for key in ['first','initial','ratio','table','arm']:
        rejects(check_group,[a,b,dict(c,**{key:a[key]})])
    for k in ['classifier','source','code','start','risk','anchors']:
        rejects(check_group,[a,b,dict(c,**{k:2})])
    bad=deepcopy(a)
    bad['first'][0][0]='bad'
    rejects(check_group,[bad,b,c])
    print('six-column shared-index cancellation, parent checks and four simultaneous comparisons passed')


if __name__=='__main__':
    test()

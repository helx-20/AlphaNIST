"""The historical old split curve is only an integration check, never a fixed-table result."""
import sys
from copy import deepcopy
from pathlib import Path
import numpy as np
from fixed_rj import (AGES,TASKS,PLAIN,FORK,label,assess,stats,check,rows,
                      SEED,REPS,SIZES,OUTCOMES,match)
from fixed_stats import analyze
from fixed_panel import paired

def sample():
    for name,offset in [('ahead',5),('behind',-5),('unresolved',0)]:
        assert assess(offset,np.arange(-2.,3.)+offset)['direction']==name
    assert assess(.8,np.full(10,.8))['direction']=='undefined'
    panel={}
    base=dict(gate='fixture',totals={})
    for h,a in enumerate(AGES):
        for j,m in enumerate([PLAIN,FORK]):
            y=np.arange(5*5*4096).reshape(5,5,4096)%(3+h+j)
            z=dict(clean=y>1,safety=y==1,timeout=y==0,by100=y==2)
            panel[m,a]=z
            base['totals'][label(m,a)]={k:z[c].sum((0,2)).tolist()
                for c,k in zip(OUTCOMES,['by_task','safety','timeout'])}
    base['pairs']=paired(panel,AGES)
    u=rows(panel)
    y=np.asarray(u)
    pp=(y[:,0,0]-y[:,1,0]).mean()/204.8
    t=dict(seed=SEED,reps=REPS,slots=SIZES[-1],epochs=list(AGES),tasks=u,
           gate='fixture',estimate=assess(pp,pp+np.arange(-1.,2.)),outcomes=list(OUTCOMES),order=[FORK,PLAIN])
    np.testing.assert_array_equal(check(t,base),y)
    for key,bad in [('order',[PLAIN,FORK]),('slots',8192),('gate','other'),
                    ('tasks',u[::-1]),('estimate',dict(t['estimate'],direction='behind'))]:
        try: check(dict(t,**{key:bad}),base)
        except AssertionError: pass
        else: raise RuntimeError(key)
    bad=deepcopy(base)
    bad['pairs']['77']['safety']['by_task'][-1]+=1
    try: check(t,bad)
    except AssertionError: pass
    else: raise RuntimeError('task')
    print('RJ45_CHECK_READY')

def history(root):
    from sprint_precision import previous
    series,slots,_=previous(root)
    x=np.stack([series['price',i].astype(np.int8)-series['plain',i] for i in AGES],-1)
    result,primary=stats(x,slots)
    match(primary,analyze(x,slots))
    assert abs(result['pp']+77/(8*204.8))<1e-12
    print('RJ45_CONTROL_OK',primary['critical'],result)

if __name__=='__main__':
    sample()
    if len(sys.argv)>1:
        history(Path(sys.argv[1]))

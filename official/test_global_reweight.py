import numpy as np
from global_reweight import weights,accumulate,summarize


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise ValueError('invalid reset attribution accepted')


if __name__=='__main__':
    p=np.repeat(.2,5)
    q=np.array([[.2]*5,[.1,.1,.2,.2,.4]])
    np.testing.assert_array_equal(weights(np.array([49,50,51]),np.array([0,0,0]),p,q,[50]),[1.,1.,2.])
    slots=np.tile(np.arange(5),3)
    time=np.repeat([49,50,51],5)
    who=np.array([0,5,5,10,14])
    row=dict(when=time,slots=slots,where=who,birth=time[who],slot=slots[who],safety=np.array([1,1,1,1,0]),
             weight=np.array([1.,.25,.25,.5,.5*4/3],np.float32).astype(np.float64),
             terminal=np.array([69,71,73,75,400]))
    result=accumulate(row,np.arange(5),p,q,[50],50,51,True)
    them=summarize(result)
    assert them['resets']==10 and them['failed_paths']==4
    assert abs(them['branch_failures']-(.75+4/3))<1.e-10
    assert abs(them['target_ht']-(.5+.5+2/3)/10)<1.e-10
    assert abs(them['target_macro']-(1/3+(2/3)/1.5)/5)<1.e-10
    assert abs(them['target_macro']-them['safety_macro']-them['timeout_macro'])<1.e-10
    reject(lambda:accumulate(row,np.arange(5),p,q,[49],50,51,True))
    reject(lambda:accumulate(row,np.arange(5),p,q,[50],50,51,False))
    reject(lambda:accumulate(dict(row,birth=np.ones_like(who)),np.arange(5),p,q,[50],50,51,True))
    # Non-power-of-two per-task counts in the 262144-slot catalog produce
    # five distinct, non-binary ratios even with equal proposal probabilities.
    sizes=np.array([51798,50026,52096,54388,53836])
    tasks=np.repeat(np.arange(5),sizes)
    slots=np.tile(np.arange(len(tasks)),5)
    probabilities=.2/sizes[tasks]
    flat=np.full((1,len(tasks)),1/len(tasks))
    unit=.2/sizes*len(tasks)
    pos=np.cumsum(sizes)-1
    stamp=np.arange(len(slots))
    r=dict(when=stamp,slots=slots,where=pos,birth=pos,slot=slots[pos],safety=np.ones(5),
           weight=unit.astype(np.float32).astype(float),terminal=pos+20)
    args=(r,tasks,probabilities,flat,[],0,len(slots)-1,False)
    fixed=accumulate(*args,uniform=True)
    np.testing.assert_array_equal(fixed[1],(5*sizes)*unit)
    np.testing.assert_array_equal(fixed[2],(5*sizes)*(unit*unit))
    z=summarize(fixed)
    np.testing.assert_allclose(z['task']['estimated_target_by_task'],1/(5*sizes),atol=0,rtol=1.e-14)
    bad=fixed.copy()
    bad[2,1]-=.01
    reject(lambda:summarize(bad))
    reject(lambda:accumulate(*args[:-1],True,uniform=True))
    print('Reset selection, split weights and change boundaries passed.')

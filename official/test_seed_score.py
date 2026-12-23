import numpy as np
from seed_score import effects,decide,check_result


if __name__=='__main__':
    assert not decide([1,0],.01) and not decide([2,-1],.2)
    assert not decide([100,100],0.) and not decide([1,1],-.1)
    assert decide([1,2],1.e-12)
    ids=np.broadcast_to(np.arange(4096)//64,(5,5,4096)).copy()
    x=(ids%3==0).astype(np.uint8)
    y=1-x
    d={'c1':x,'c2':y,'m1':y,'m2':x}
    a=effects(d,ids,reps=100)
    assert a['net']==0 and a['contrasts']['pooled']['macro']['interval']==[0.,0.]
    assert not a['passed'] and a['pairs'][1]['net']<0
    d.update(c2=x.copy(),m2=y.copy())
    a=effects(d,ids,reps=100)
    assert a['passed'] and a['contrasts']['pooled']==a['contrasts']['first']==a['contrasts']['second']
    assert a['net']==2*(int(y.sum())-int(x.sum()))
    full=effects(d,ids)
    check_result(full,a['counts'],d,ids)
    from copy import deepcopy
    y0=np.zeros_like(x)
    y1=y0.copy()
    y1[0,0,0]=1
    rare=dict(c1=y0,m1=y1,c2=y0,m2=y1)
    near=effects(rare,ids)
    assert not near['passed'] and near['contrasts']['pooled']['macro']['interval'][0]==0.
    forged=deepcopy(near)
    forged['passed']=True
    forged['contrasts']['pooled']['macro']['interval'][0]=.00001
    try:
        check_result(forged,near['counts'],rare,ids)
    except AssertionError:
        pass
    else:
        raise AssertionError('unverified lower bound')
    d.update(c2=y.copy())
    assert not effects(d,ids,reps=100)['passed']
    print('SEED_SCORE_OK')

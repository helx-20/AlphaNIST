"""A changing reset schedule must not change common slot indices or cached uniforms."""
import numpy as np
from fixed_compare import compare


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('mismatch accepted')


def sample():
    g=np.random.default_rng(878)
    u=g.random(65536*2)
    slots=(u*64).astype('int32')
    p=np.full(64,1/64)
    x=np.r_[np.full(2000,8),np.zeros(2096)]
    l=dict(raw=u,slots=slots[:90003],age=x,p=p,pick=[3,2],scores=np.ones(4096),total=42,used=0,steps=0)
    r=dict(l,raw=u[:65536],slots=slots[:53300],pick=[2,6],total=26,used=26,steps=403)
    y=compare(l,r)
    assert y['common']==1 and y['shared']==y['same_score']==2000
    assert y['resets']==53300 and y['generated']==65536 and y['extra_steps']==[0,403]
    for key in ('p','slots','raw'):
        v=r[key].copy()
        v[-1]+=.5 if key!='slots' else 1
        reject(lambda:compare(l,dict(r,**{key:v})))
    t=compare(l,dict(r,scores=r['scores']+.1))
    assert not t['same_score'] and abs(t['max_gap']-.1)<1.e-12


if __name__=='__main__':
    sample()
    print('FIXED_COMPARE_OK')

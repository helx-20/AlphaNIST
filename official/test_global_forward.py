"""Small probes for change boundaries, censoring and unequal draw probabilities."""
import numpy as np
import torch
from global_forward import select, tally, check_draws


def rejects(fun):
    try:
        fun()
    except AssertionError:
        return
    raise AssertionError('invalid update accepted')


def test():
    ticks=np.array([0,63650,63651,64000,64001,127650,127651,128000,128001,159650,159651])
    for k in range(3):
        assert np.flatnonzero(select(ticks,k)).tolist()==[4*k,4*k+1]
    p=np.array([.5,.5])
    q=np.array([.75,.25])
    raw=np.array([0,0,0,1])
    a,b,c=tally(raw,np.array([0,1,0,2]),p,q)
    np.testing.assert_allclose(a,[[4/3,2/3,0],[0,0,2]])
    assert b.tolist()==[[2,1,0],[0,0,1]] and abs(c-16/3)<1.e-10
    rejects(lambda:tally(raw,np.array([0,1,0,3]),p,q))
    tables=[q,q[::-1].copy(),p]
    t=torch.tensor(np.stack(tables))
    births=torch.tensor([[0,0],[1,0],[8,0],[10,1],[16,1],[18,0]])
    draws=dict(seed=760066,tick=12,after=[4,8],reset_offset=[3,5],
               uniforms=torch.full((6,),.4,dtype=torch.float64),versions=t,resets=births,total=6)
    def check(d):
        check_draws(d,tables,66,2,[4,8,12])
    check(draws)
    rejects(lambda:check(dict(draws,reset_offset=[2,4])))
    stale=births.clone()
    stale[3,1]=0
    rejects(lambda:check(dict(draws,resets=stale)))
    altered=t.clone()
    altered[1]=altered[0]
    rejects(lambda:check(dict(draws,versions=altered)))


if __name__=='__main__':
    test()
    print('forward boundaries and weights passed')

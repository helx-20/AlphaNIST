"""Check all three frozen-gradient comparisons and the physical start ledger."""
import numpy as np
from reset_compare import compare,validate,POLICY,NETS,LAW,RISK


def trials():
    rng=np.random.default_rng(1837)
    a=rng.standard_normal((16,50))
    b=a+1
    c=a-1
    z=compare(a,b,c,reps=200)['rows']
    assert abs(z['fresh']['delta']-50)<1.e-8
    assert abs(z['roulette']['shift']-50)<1.e-8
    np.testing.assert_allclose(z['fresh_minus_roulette']['single'],[0,0],atol=1.e-8)
    z=compare(a,2*a,a,reps=1000)['rows']
    np.testing.assert_allclose(z['fresh_minus_roulette']['single'],[-v for v in z['roulette']['single'][::-1]])
    assert abs(z['fresh']['delta'])<1.e-10
    assert z['fresh_minus_roulette']['simultaneous'][1]<0


def ledger():
    change=[[t,3000,65,20,20] for t in range(8,384,8)]
    starts=[(65,45) if t%8==0 else (65,65) for t in range(384)]
    starts[0]=(4096,4096)
    r=dict(arm='fresh',index=1000,rank=0,actor=POLICY,table=LAW,risk=RISK,nets=NETS,
           seed=7720000,warm=352,ages=[65,4031]+[0]*349,incoming=[0,200,3896,0],
           totals=[0,65*32,65*31,57],replay_max=0.,mass=114482.,copies=20*47,forks=20*47,
           starts=starts,unused_final=65,drawn=4096+384*65,allocation=change,
           active=[[k,20,20] for k in [0,8,16,24]])
    totals=validate(r,'fresh',1000,0)
    assert totals[5]==65*32 and totals[6]==65*32-80
    assert totals[3]-totals[4]==20*47
    for record in ({**r,'unused_final':0},{**r,'copies':0},
                   {**r,'starts':starts[:352]+[(65,65)]+starts[353:]}):
        try:
            validate(record,'fresh',1000,0)
        except AssertionError:
            pass
        else:
            raise AssertionError('missed reset error')


if __name__=='__main__':
    trials()
    ledger()
    print('paired direct difference, mean shift and first-action counts passed')

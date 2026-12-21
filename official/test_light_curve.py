"""Use all four checkpoints in a two-block comparison and retain slot pairing."""
import numpy as np
from light_curve import decision


def run():
    x=np.ones((5,100),dtype=int)
    slots=np.arange(500).reshape(5,-1)//2
    def drop(n):
        a=x.copy()
        a.flat[:n]=0
        return a
    a=[drop(i) for i in [2,3,4,5,7,6]]
    b=[drop(i) for i in [5,4,5,8,4,3]]
    assert decision(a,b[:5],slots)['status']=='collect'
    v=decision(a,b,slots)
    assert v['status']=='rising' and v['earlier']==[3,4] and v['recent']==[5,6]
    assert abs(v['change']['method']['macro']['pp']-.6)<1.e-12
    assert abs(v['change']['ordinary']['macro']['pp']+.4)<1.e-12
    assert abs(v['change']['gap']['macro']['pp']-1.)<1.e-12
    assert abs(v['gap_recent']['macro']['pp']-.6)<1.e-12
    assert decision(b,a,slots)['status']=='declining'
    odd=decision(a+[drop(10)],b+[drop(60)],slots)
    assert odd['change']==v['change'] and odd['recent']==[5,6]
    extra=decision(a+[x,x],b+[drop(4),drop(4)],slots)
    assert extra['recent']==[7,8] and extra['earlier']==[5,6] and extra['status']=='declining'
    same=decision([x]*6,[x]*4+[drop(1)]*2,slots)
    assert same['status']=='level' and same['change']['gap']['macro']['pp']==-.2
    c=decision(a,a,slots)
    assert c['change']['gap']['macro']['interval']==[0.,0.]
    assert c['gap_recent']['macro']['interval']==[0.,0.]
    # Two late improvements of opposite signs cancel in the difference of averages.
    d=decision([x]*6,[x]*2+[drop(5),drop(5),drop(9),drop(1)],slots)
    assert d['status']=='level' and d['change']['method']['macro']['pp']==0
    print('LIGHT_CURVE_OK')


if __name__=='__main__':
    run()

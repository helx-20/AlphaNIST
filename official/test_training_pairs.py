"""A gap reversal can span two points on a single paired trial."""
import numpy as np
from training_pairs import compare


def run():
    slots=np.broadcast_to(np.arange(12)%6,(4,5,12))
    clean=np.zeros_like(slots)
    unsafe=np.full_like(slots,2)
    a=compare(dict(c1=clean,m1=unsafe,c2=unsafe,m2=clean),slots,draws=100)
    v=a['contrasts']
    assert v['ordinary_2_minus_1']['macro']['pp']==-100.
    assert v['method_2_minus_1']['macro']['interval']==[100.,100.]
    assert v['change_in_gap']['macro']==dict(pp=200.,interval=[200.,200.])
    assert a['transitions']['ordinary']['lost']==240
    assert a['transitions']['method']['won']==240
    late=unsafe.copy()
    late[:,:,1::2]=3
    b=compare(dict(c1=unsafe,m1=late,c2=late,m2=unsafe),slots,draws=100)
    assert b['transitions']['ordinary']['both_failed']==240
    assert b['transitions']['ordinary']['safety_to_timeout']==120
    assert b['contrasts']['change_in_gap']['macro']['interval']==[0.,0.]
    print('TRAINING_PAIRS_OK')


if __name__=='__main__':
    run()

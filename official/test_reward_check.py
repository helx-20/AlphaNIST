"""Check simultaneous flags, first-action reward and exact paired components."""
import numpy as np
from reward_check import extract,metrics,paired,intervals,GAMMA


def test():
    # Three clean successes, one simultaneous contact and one timeout.
    flags=np.array([[[0,0,0,1,0],[0,0,0,1,0],[0,0,0,1,1],[0,1,0,1,0],[0,0,0,0,1]]])
    age=np.array([[1,4,375,2,375]])
    ok=np.array([[1,1,1,0,0]])
    a=extract(flags,age,ok)
    result=metrics(a)
    assert result['clean']==3 and result['flag']==4 and result['simultaneous']==1
    assert result['mean_steps']==380/3 and result['median_steps']==4
    assert result['success_component']==.8
    np.testing.assert_allclose(result['discounted_success'],(1+GAMMA**3+GAMMA**374+GAMMA)/5)
    b={k:v.copy() for k,v in a.items()}
    b['length'][0,0]=3
    b['discounted'][0,0]=GAMMA**2
    for v in b.values():
        v[:,[1,4]]=v[:,[4,1]]
    p=paired(a,b)
    assert p['both_clean']==2 and p['shared_mean_step_change']==1.
    # Reset to a custom outcome on the gained trial to separate gain and loss.
    b['length'][0,4]=2
    b['discounted'][0,4]=GAMMA
    r=paired(a,b)
    np.testing.assert_allclose(r['both_flag_change'],(GAMMA**2-1)/5)
    np.testing.assert_allclose(r['gained_component'],GAMMA/5)
    np.testing.assert_allclose(r['lost_component'],GAMMA**3/5)
    # All occurrences come from one slot. Resampling cannot change their proportions.
    ci=intervals(a,b,np.zeros_like(age),repeats=101)
    for k in ('rj45','all'):
        for field,limits in ci[k].items():
            np.testing.assert_allclose(limits,[r[field]]*2,atol=1e-13)


    # Even highly unequal slot sizes must keep both tasks at 50% each.
    two={k:np.ones((2,5),dtype=v.dtype) for k,v in a.items()}
    other={k:v.copy() for k,v in two.items()}
    other['length'][0]+=4
    other['discounted'][0]*=GAMMA**4
    other['length'][1]+=2
    other['discounted'][1]*=GAMMA**2
    ci=intervals(two,other,np.array([[1,1,1,1,2],[3,3,4,5,6]]),repeats=177)
    np.testing.assert_allclose(ci['all']['shared_mean_step_change'],[3,3])
    np.testing.assert_allclose(ci['rj45']['shared_mean_step_change'],[2,2])
    np.testing.assert_allclose(ci['all']['discounted_change'],[(GAMMA**4+GAMMA**2)/2-1]*2)


if __name__=='__main__':
    test()
    print('PASS')

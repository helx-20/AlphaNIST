"""Keep terminal, root and slot units distinct, even across failure causes."""
import numpy as np
from admitted_mass import profile


def exercise():
    # One reset has both a safety leaf and a timeout. Another reset repeats
    # its slot. The last reset on rank one uses a large index.
    x=np.array([[0,0,0,1,.25,.25,0],
                [1,0,0,0,.25,.25,1],
                [2,2,0,1,1.,1.,1],
                [3,500000000,1,1,2.,2.,2.]],float)
    ages=np.array([40,350,1,350])
    baseline=dict(early=np.array([1,0,0]),later_safety=np.array([0,0,2]),timeout=np.array([0,0,1]))
    baseline['safety']=baseline['early']+baseline['later_safety']
    baseline['any']=baseline['safety']+baseline['timeout']
    d=profile(x,ages,True,baseline)
    assert d['actual']=='loss'
    a=d['per_epoch']['any']
    w=a['loss']
    assert (w['events'],w['roots'],w['slots'],w['mass'])==(4,3,2,3.5)
    assert (w['leaf_sq'],w['root_sq'],w['slot_sq'])==(5.125,5.25,6.25)
    assert w['support']==dict(shared=1,added=1,lost=1,added_terminals=1,added_mass=2.,lost_terminals=3)
    assert a['draw']['mass']==4 and a['draw']['events']==3 and a['draw']['leaf_sq']==6
    assert a['ordinary']['root_ess']==4 and a['ordinary']['slot_ess']==1.6
    assert d['per_epoch']['later_safety']['draw']['roots']==1
    d=profile(x[:1],ages[:1],False)
    assert d['actual']=='draw' and d['per_epoch']['any']['draw']['mass']==0
    assert d['per_epoch']['any']['loss']['leaf_ess']==1
    assert 'ordinary' not in d['per_epoch']['any']
    x[0,5]=1/3
    one=profile(x[:1],ages[:1],True)
    assert one['per_epoch']['any']['loss']['mass']==float(np.float32(1/3))
    try:
        profile(x,np.array([40,349,1,350]),True)
    except AssertionError:
        pass
    else:
        raise AssertionError('Bad age passed')


if __name__=='__main__':
    exercise()
    print('PASS')

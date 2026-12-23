"""Match streams by their pre- and post-sampling state. A matching first observation is separate."""
from copy import deepcopy

from first_alignment import compare


def fixture(offset):
    def seq(s,start):
        return dict(seed=s,before=list(range(start,start+32)),after=list(range(start+1,start+33)),
                    actions=[start+i for i in range(32)],update=start+32)
    return dict(first=[1,2],initial=[3,4],actions=[seq(68,offset),seq(69,0)])


def test():
    a=fixture(0)
    b=fixture(9)
    b['actions'][1]['actions'][1:]=[0]*31
    u,v=compare(a,b)
    assert u['offsets']==[(9,23)] and v['offsets']==[(0,32)]
    assert u['pairs'][0]==(9,0) and u['pairs'][-1]==(31,22)
    assert u['actions']==u['before']==u['after']==[]
    assert v['actions']==[0] and len(v['before'])==len(v['after'])==32
    assert not u['update_equal'] and v['last']==[True,True]
    assert compare(b,a)[0]['offsets']==[(-9,23)]
    c=deepcopy(b)
    c['actions'][0]['after'][0]=-5
    r=compare(a,c)[0]
    assert r['adjacent']==[31,30] and r['offsets']==[(9,22)]
    for key in ('first','initial'):
        c=deepcopy(b)
        c[key].reverse()
        try:
            compare(a,c)
        except AssertionError:
            continue
        raise AssertionError(key)


if __name__=='__main__':
    test()
    print('ALIGNMENT_OK')

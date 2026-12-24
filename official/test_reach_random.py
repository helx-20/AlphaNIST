from copy import deepcopy
from reach_random import units,group
from test_reach_source import fail


def create(offset):
    def stamp(n):
        return f'{n:064x}'
    def action(i):
        b=[stamp(i+j) for j in range(33)]
        return dict(seed=i+72,before=b[:-1],after=b[1:],actions=[stamp(j+offset) for j in range(32)],update=b[-1])
    return dict(initial=[stamp(50+offset),stamp(100+offset)],
                first=[[stamp(j),stamp(offset),stamp(j+offset)] for j in range(2)],
                actions=[action(i) for i in range(2)])


def test():
    raw=create(10)
    x=units(raw,72)
    y=units(create(30),72)
    cases=dict(plain=x,tree=y,plain36=deepcopy(x),tree36=deepcopy(y))
    for r in group(cases)['full']:
        assert r['before']==r['after']==32 and r['common']==33
        assert r['uniform'] and not r['slots'] and r['actions']==0
    bad=deepcopy(raw)
    bad['actions'][0]['before'][0]='bad'
    fail(units,bad,72)
    fail(units,raw,73)
    bad=deepcopy(raw)
    bad['actions'][0]['before'][11]='a'*64
    assert units(bad,72)[0]['contiguous']==30
    cases['tree'][0]['before']=['b'*64]*32
    assert group(cases)['full'][0]['before']==0
    cases['tree'][1]['first'][0]='0'*64
    fail(group,cases)
    print('Separate reset and action stream comparisons passed.')


if __name__=='__main__':
    test()

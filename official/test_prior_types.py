"""Descriptive baselines must retain the matched pair and the two other controls."""
from prior_types import sensitivity


def example(failures):
    n=[4096,4096,4096,4096,1024,1024,2048]
    return {'all':{'failed':sum(failures)},
            'by_tag':[dict(done=d,failed=y) for d,y in zip(n,failures,strict=True)]}


def run():
    base={'ordinary':example([1,1,0,1,2,3,3]),
          'c70':example([2,2,2,2,1,1,0]),'c72':example([1,1,1,2,3,0,0])}
    method=example([0,1,1,1,1,1,2])
    got=sensitivity(base,method)
    assert got['matched']['sum']==4 and got['other_two']['sum']==2
    assert got['matched']['net'][-1]==1 and got['all_three']['net'][-1]==-1
    assert abs(got['all_three']['pp']-800./(3*20480))<1.e-12
    base['c70']['by_tag'][3]['done']+=1
    try:
        sensitivity(base,method)
    except AssertionError:
        pass
    else:
        raise AssertionError('mismatched denominators')


if __name__=='__main__':
    run()
    print('PRIOR_TYPES_OK')

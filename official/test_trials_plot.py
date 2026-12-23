"""Check actual admissions, row alignment and pass conditions without drawing."""
from copy import deepcopy
from trials_plot import checked,rows,source


def test():
    data=rows()
    assert [r.wave for r in data[:6]]==[1,2,3,4,5,6]
    assert [r.passed for r in data[:6]]==[False]*5+[True]
    assert (data[5].first,data[5].second)==(50,155)
    if (source.ROOT/'confirmRepeat53.json').is_file():
        assert data[6].wave==30 and data[6].label=='第 6 组原样复现'
    r=source.read(source.ROOT,'confirmMemory53')[0]
    x=checked(r)
    assert x==data[5]
    for patch in (lambda z:z.update(passed=False),
                  lambda z:z['net_success'].reverse(),
                  lambda z:z['contrasts']['pooled']['macro'].update(interval=[-1,1]),
                  lambda z:z['contrasts']['pair2']['macro'].update(pp=0)):
        changed=deepcopy(r)
        patch(changed['result'])
        try:
            checked(changed)
        except AssertionError:
            continue
        raise RuntimeError('plot accepted inconsistent proof')
    print('TRIALS_PLOT_OK')


if __name__=='__main__':
    test()

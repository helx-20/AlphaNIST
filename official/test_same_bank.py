"""The controls and methods contribute with opposite signs to the change in gap."""
import numpy as np

from same_bank import calculate, checked_log, EVAL, SCREEN


def reject(fn):
    try:
        fn()
    except (AssertionError, ValueError):
        return
    raise AssertionError('bad record accepted')


def test_estimates():
    def z(n):
        a = np.zeros((5, 4096), dtype=np.int8)
        a.ravel()[:n] = 1
        return a
    trials = dict(ordinary=z(20400), mean=z(20440), c70=z(20430), c72=z(20450),
                  m70=z(20410), m72=z(20470))
    held = {s: dict(method='mean', net=n, pp=100*n/81920) for s,n in [(70,-36),(72,64)]}
    slots = np.arange(20480).reshape(5,4096)//4
    r = calculate(trials, slots, held, 200)
    assert r['reference']==20400 and r['other_above']==2 and r['other_mean']==20440
    a, b = r['rows']
    assert (a['shrink'], a['change_ordinary'], a['change_candidate']) == (60,30,30)
    assert (b['shrink'], b['change_ordinary'], b['change_candidate']) == (20,50,-30)
    assert a['won']==0 and a['lost']==20 and b['won']==20 and b['lost']==0
    f = r['effects']
    assert f['gap_mean']['macro']['pp']==0
    for key in ('base_mean','ordinary_mean','ordinary_all','shrink_mean'):
        assert abs(f[key]['macro']['pp']-100*40/20480)<1.e-11
    assert f['method_mean']['macro']['pp']==0
    assert f['shrink_mean']['macro']['interval'][0] > 0
    reject(lambda:calculate(trials, slots, {70:held[70]}, 100))
    reject(lambda:calculate(dict(trials, m70=z(100)*2), slots, held, 100))


def test_evidence():
    t = dict(log='logsha', model=dict(sha='modelsha'))
    lines = [f'REVISIT trial 1 modelsha logsha {SCREEN} {EVAL}',
             'EVAL_START 1 NVIDIA GeForce RTX 4090 D, 24000, 50, 0 /logs/model_54000.pt']
    lines += ['EVAL_DONE 2560 []']*8
    lines += ['EVAL_FILES trial result summary', 'EVAL_VERIFIED trial 1']
    log = '\n'.join(lines)
    def check(x):
        return checked_log('trial', x, t, 'result', 'summary', 'parallel')
    assert check(log)==1
    for a in ('modelsha', 'logsha', 'result', 'summary', '4090 D', 'VERIFIED',
              'EVAL_DONE', SCREEN, EVAL, '54000'):
        reject(lambda:check(log.replace(a,'changed',1)))
    reject(lambda:check(log+'\n'+lines[-1]))


if __name__ == '__main__':
    test_estimates()
    test_evidence()
    print('SAME_BANK_OK')

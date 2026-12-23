"""Boundary checks for the task and slot decompositions of a reset sample."""
from math import isclose
from global_gap_note import decompose


def row(n,q,p):
    cells=dict(starts=n,estimated_raw_by_task=q,estimated_target_by_task=p)
    return dict(task=cells,resets=sum(n),sampled=sum(i*x for i,x in zip(n,q,strict=True))/sum(n),
                target_macro=sum(p)/5)


def test():
    q=[.3,.1,.1,.1,.1]
    p=[.1,.05,.05,.05,.05]
    n=[6,1,1,1,1]
    def check(data,expected):
        eq,b,w,bl,wf=decompose(data)
        for x,y in zip((eq,b,w,bl,wf),expected,strict=True):
            assert isclose(x,y,abs_tol=1.e-12)
        for diff in (b+w,bl+wf):
            assert isclose(data['sampled']-data['target_macro'],diff,abs_tol=1.e-12)
    check(row(n,q,p),(.14,.08,.08,.02,.14))
    check(row(n,q,q),(.14,.08,0,.08,0))
    check(row([1]*5,q,p),(.14,0,.08,0,.08))
    check(row([1]*5,p,q),(.06,0,-.08,0,-.08))
    for k,v in [('sampled',.14),('target_macro',.08),('resets',11)]:
        try:
            decompose(dict(row(n,q,p),**{k:v}))
        except AssertionError:
            continue
        raise AssertionError(k)


if __name__=='__main__':
    test()
    print('OK task shares and within-task standardization in both orders')

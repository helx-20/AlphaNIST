"""CPU tests of age alignment, raw predictions, clustering and locked selection."""
import copy
import numpy as np
from warm_score import plateau, metrics, breakdown, gate, choose


def test():
    assert not plateau([1,.9,.9,.9,.9])
    assert plateau([1,.9,.899,.898,.898,.897])
    assert not plateau([1,.9,.9,.9,.9,.895])
    assert not plateau([1,.9,.8,.7,.6,.5])
    row=metrics([-1,2],np.array([False,True]),.5,[0,1])
    assert row['mse']==1 and row['brier']==0 and row['bias']==0
    assert abs(row['bias_se_slots']-1)<1.e-12 and row['reliability']['ece']==0
    lengths=np.array([1,32,33,128,256,257,320,321,350])
    failed=lengths>=257
    q=np.repeat(failed.astype(float),lengths)
    rows=breakdown(q,lengths,failed,np.arange(len(lengths)),np.arange(len(lengths))%5,.2)
    assert rows['ages']['0']['n']==9 and rows['ages']['32']['n']==7
    assert rows['ages']['256']['n']==4 and rows['ages']['320']['n']==2
    assert rows['ages']['320']['rate']==1. and not gate(rows)['passed']
    lengths=np.tile(lengths,51)
    failed=lengths>=257
    q=np.repeat(failed.astype(float),lengths)
    rows=breakdown(q,lengths,failed,np.arange(len(lengths)),np.arange(len(lengths))%5,.2)
    assert gate(rows)['passed']
    shift=lengths.cumsum()-lengths
    q[shift[lengths>320]+320]-=.11
    biased=breakdown(q,lengths,failed,np.arange(len(lengths)),np.arange(len(lengths))%5,.2)
    assert not gate(biased)['checks']['bias_320']
    assert gate(biased)['checks']['all_bias']
    candidate=dict(report=rows,trace=[.9]*6)
    cases=dict(plain=candidate,clock=copy.deepcopy(candidate))
    assert choose(cases)=='plain'
    cases['plain']['report']=biased
    assert choose(cases)=='clock'
    cases['clock']['trace']=[.9]*5
    assert choose(cases) is None
    print('WARM_SCORE_OK')


if __name__=='__main__':
    test()

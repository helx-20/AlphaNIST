"""Match the online projection against the full-history integral on artificial trajectories."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from steer_policy import IDS
from matrix_policy import wrap,BASE,AMPS,Adjustment
from matrix_score import frozen
from sense_actor import bounded,head,coefficients
from sensitivity_shift import offset
from sensitivity_model import standardized,risk,predict


def test():
    torch.set_num_threads(4)
    rng=np.random.default_rng(3244)
    length=np.array([1,2,8,16,17,42,220,349,350,350],dtype=np.int64)
    b=rng.normal(size=(int(length.sum()),8))*np.array([1.e-4,.05]*4)
    b[:20]=0
    b[-350:]*=.0001
    ref,total=offset(b,length)
    cost=torch.zeros(len(length),dtype=torch.double)
    start=length.cumsum()-length
    for t in range(350):
        active=np.flatnonzero(length>t)
        j=start[active]+t
        v,sub=bounded(torch.from_numpy(b[j]),cost[active])
        cost[active]=sub
        np.testing.assert_allclose(v.numpy(),ref[j],rtol=1.e-12,atol=1.e-12)
    np.testing.assert_allclose(total,cost.numpy(),rtol=1.e-12,atol=1.e-12)
    assert len(IDS)==5 and AMPS=={'vthree72':3}
    if Path('matrixChoice92.json').is_file():
        policies,c=frozen()
        for j in range(5):
            a=policies['b3'][j]
            np.testing.assert_array_equal(a,np.eye(8)*AMPS['vthree72'])
            np.testing.assert_array_equal(ref@a.T,AMPS['vthree72']*ref)
            assert np.max(9.*total)<=2.25+1.e-12
    op=Path(__file__).with_name('evaluate.py')
    wrapped=wrap(op.read_text())
    compile(wrapped,str(op),'exec')
    print('ADJUSTMENT_OPERATOR',hashlib.sha256(wrapped.encode()).hexdigest())
    file=Path('Sensitivity88v1Sealed.pt')
    if file.exists():
        torch.manual_seed(1252)
        before=torch.get_rng_state()
        model=head(file,'cpu')
        assert torch.equal(before,torch.get_rng_state())
        a=torch.randn(4096,161)
        a[:,159:161]=a[:,159:161].softmax(1)*.12
        t=torch.arange(len(a))%350
        tag=t%5
        what=coefficients(model,a[:,:150],a[:,150:158],a[:,158],a[:,159:],t,tag)
        expect=predict(model[1],standardized(a,t,tag,model[0]),risk(a)).double()*.7350562589429747
        torch.testing.assert_close(what,expect,rtol=2.e-7,atol=1.e-9)
        print('SEALED_MODEL',len(a))
    print('PASS policy budget, base evaluator, known physical IDs')


if __name__=='__main__':
    test()

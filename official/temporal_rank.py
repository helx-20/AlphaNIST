"""A frozen conditional hazard can rank both ends of a periodic split."""
from pathlib import Path

import torch

from state_risk import digest

AHEAD = '5dba1336d0e0d507c4fd662db2d29f71fb5c021c66d909b26ba9e5e01f353ae9'
TIMED = {'softtime':'adjusted_mixture','producttime':'adjusted_product'}
INPUTS = ('episode_safety','within_eight_given_safety','ranking_score')


def parameters():
    from safety_timing import FROZEN, WINDOW
    from timing_calibration import fixed_input
    record = fixed_input(Path(__file__).with_name('timingCalibration53.json'))
    if record['base']!=FROZEN or record['timing']!=AHEAD or record['window']!=WINDOW:
        raise ValueError('Unexpected frozen pair')
    return record['curves']


def transform(p,curve):
    assert curve['clip']==1.e-6 and curve['slope']>0
    return torch.sigmoid(torch.logit(p.double(),eps=curve['clip'])*curve['slope']+curve['offset'])


def combine(method,c,h,curves):
    from safety_timing import combined
    assert method in TIMED and c.shape==h.shape
    torch._assert_async(((c>=0)&(c<=1)&(h>=0)&(h<=1)).all(),'invalid temporal input')
    first=transform(c,curves['safety'])
    second=transform(h,curves['timing'])
    return combined(first,second) if TIMED[method]=='adjusted_mixture' else first*second


def metadata(method):
    from safety_timing import FROZEN
    from timing_calibration import LOCK
    return dict(method=method,rule=TIMED[method],safety=FROZEN,model=AHEAD,calibration=LOCK,
                fields=list(INPUTS))


class TemporalRank:
    def __init__(self,method,model,device):
        if method not in TIMED or digest(model)!=AHEAD:
            raise ValueError('Unregistered ranking or timing model')
        self.method=method
        self.curves=parameters()
        # Restoring network weights constructs a randomly initialized CPU module first.
        # Preserve the original random stream for actions and minibatch shuffling.
        with torch.random.fork_rng(devices=[]):
            from safety_timing import network
            self.net=network(model,device='cpu').requires_grad_(False).to(device)
        if digest(model)!=AHEAD:
            raise ValueError('Timing model changed during load')
        self.fields=metadata(method)
        self.high=[]
        self.low=[]

    @torch.inference_mode()
    def score(self,x,c):
        h=self.net(x).softmax(1)[:,1]
        assert x.shape==(len(c),294) and h.dtype==c.dtype==torch.float32
        rank=combine(self.method,c,h,self.curves)
        self.observed=torch.stack((c,h,rank.float()),1)
        return rank

    def record(self,p):
        # Record the drawn member followed by the three survivors of each quartet.
        self.high.append(self.observed[p.src])
        self.low.append(self.observed[torch.cat((p.dst[:,None],p.keep),1)])

    def data(self):
        return dict(**self.fields,high=torch.cat(self.high).cpu(),low=torch.cat(self.low).cpu())


def validate(method,rows,data):
    from continuation_pairs import rankings
    import numpy as np
    check=metadata(method)
    assert set(data)==set(check)|{'high','low'}
    assert all(data[k]==v for k,v in check.items())
    curves=parameters()
    assert len(rows)>0 and np.isin(rows[:,7],(1,3)).all()
    report=check.copy()
    for k,shape in [('high',(len(rows),3)),('low',(int(rows[:,7].sum()),4,3))]:
        v=data[k]
        assert tuple(v.shape)==shape and v.dtype==torch.float32
        a=v.numpy().reshape(-1,3)
        assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1
        if k=='high':
            np.testing.assert_array_equal(a[:,2],rows[:,6])
        else:
            assert np.all(v.numpy()[:,:,2]<=np.repeat(rows[:,6],rows[:,7].astype(int))[:,None])
        for i in range(0,len(a),131072):
            part=a[i:i+131072]
            expected=rankings(part[:,:2],curves)[TIMED[method]]
            np.testing.assert_allclose(part[:,2],expected,atol=1.e-12,rtol=1.e-7)
        report[k]=dict(frames=len(a),means=a.mean(0,dtype=np.float64).tolist())
    return report

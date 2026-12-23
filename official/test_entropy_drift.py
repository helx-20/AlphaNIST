"""The Gaussian two-tail expression agrees with the CDF at each limit."""
import torch
from entropy_drift import exceed


if __name__=='__main__':
    x=torch.arange(520,dtype=torch.float64).reshape(65,8)/80-3
    sd=torch.arange(1,9,dtype=x.dtype)/7
    cap=torch.arange(1,8,dtype=x.dtype)*.5
    a=exceed(x,sd,cap)
    b=exceed(-x,sd,cap)
    assert a['positive']==b['negative'] and a['negative']==b['positive']
    assert a['probability']==b['probability']
    expected=1-torch.distributions.Normal(x[:,:7],sd[:7]).cdf(cap)
    expected+=torch.distributions.Normal(x[:,:7],sd[:7]).cdf(-cap)
    torch.testing.assert_close(torch.tensor(a['probability'],dtype=x.dtype),expected.mean(0),atol=1e-14,rtol=0)
    assert abs(a['any_arm']-float((1-(1-expected).prod(1)).mean()))<1.e-14
    low=exceed(torch.zeros_like(x),sd*.01,cap)
    assert low['any_arm']<1.e-12
    print('ENTROPY_DRIFT_OK')

import torch
import torch.nn.functional as F

from safety_timing import combined, conditional_ce, estimate, lead, predict


def main():
    torch.set_num_threads(2)
    t = torch.tensor([1,8,9,10,375])
    expected = torch.tensor([i for n in t.tolist() for i in range(n,0,-1)])
    assert torch.equal(lead(t),expected)
    assert int((expected<=8).sum())==33
    safety = torch.tensor([0.,1.,1.,1.,.5])
    soon = torch.tensor([1.,0.,.5,1.,.25])
    torch.testing.assert_close(combined(safety,soon),torch.tensor([0.,.125,.5625,1.,.171875]))
    x = torch.randn(len(expected),2)
    ref = []
    for part in x.split(t.tolist()):
        y = torch.zeros(len(part),dtype=torch.long)
        y[-8:] = 1
        ref.append(F.cross_entropy(part,y))
    torch.testing.assert_close(conditional_ce(x,t),torch.stack(ref).mean().double(),atol=2e-7,rtol=1e-6)
    obs = torch.randn(len(expected),294)
    pair = obs,t
    a, i, curve = estimate(pair,pair,torch.zeros(294),torch.ones(294),epochs=2)
    b, j, curve2 = estimate(pair,pair,torch.zeros(294),torch.ones(294),epochs=2)
    assert i==j and curve==curve2
    assert torch.equal(predict(a,obs),predict(b,obs))
    assert float(conditional_ce(predict(a,obs),t))==min(z['ce'] for z in curve)
    print('SAFETY_TIMING_OK')


if __name__=='__main__':
    main()

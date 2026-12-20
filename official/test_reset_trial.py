import torch
from reset_trial import distributions, draw_reset

torch.set_num_threads(2)
cells=torch.arange(35).repeat_interleave(2)
q=distributions(cells,torch.arange(len(cells))/len(cells))
for name,probs in q.items():
    draws=draw_reset(cells,probs,110,50000)
    assert torch.equal(cells[draws]%5,torch.arange(5).repeat_interleave(50000))
    empirical=torch.bincount(draws,minlength=len(cells))/50000
    assert (empirical-probs).abs().max()<.01
    iw=q['uniform']/probs
    torch.testing.assert_close(probs*iw,q['uniform'])
    assert iw.max()<=5.00001

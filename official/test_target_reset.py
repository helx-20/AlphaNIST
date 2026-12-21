from types import SimpleNamespace
import torch
from adaptive_reset import high_risk
from target_reset import probabilities,TestStarts


def check():
    cells=torch.repeat_interleave(torch.arange(5),torch.tensor([8,21,29,66,108]))
    gen=torch.Generator().manual_seed(10)
    cells=cells[torch.randperm(len(cells),generator=gen)]
    score=torch.randint(10,cells.shape,generator=gen).float()/10
    task,high=high_risk(cells,score)
    p,q=probabilities(cells,high)
    for i in range(5):
        assert p[task==i].unique().numel()==1
        assert abs(q[task==i].sum().item()-.2)<1e-12
    zero=TestStarts(cells,76)
    a=TestStarts(cells,76,high)
    b=TestStarts(cells,76,high)
    raw=torch.cat([zero.draw(65536) for _ in range(24)])
    biased=torch.cat([a.draw(65536) for _ in range(24)])
    by_batch=torch.cat([b.draw(n) for _ in range(24) for n in [1,1000,0,5650,58885]])
    assert torch.equal(biased,by_batch) and torch.equal(task[raw],task[biased])
    assert torch.equal(a.counts,b.counts) and torch.equal(zero.ratio,torch.ones_like(zero.ratio))
    assert torch.allclose(q*a.ratio.double(),p,atol=1e-8,rtol=0)
    assert (torch.bincount(biased)/len(biased)-q).abs().max()<.001
    f=(high>0).float()
    target=p@f.double()
    assert (f[biased].mean()-target)>.2
    assert abs((f[biased]*a.ratio[biased]).mean()-target)<.002
    assert abs(a.audit()['reset_ess']/a.total-a.audit()['expected_relative_ess'])<.003
    slots=torch.zeros(19,dtype=torch.int32)
    def reset(*,env_ids,state_ids):
        slots[env_ids]=state_ids[env_ids]
        return slots
    acc=SimpleNamespace(sampled_slots=slots,_sampler=SimpleNamespace(reset=reset))
    a.attach(acc)
    for ids in [torch.arange(19),torch.tensor([17,1,5]),torch.tensor([10,13,17])]:
        acc._sampler.reset(env_ids=ids)
        assert torch.equal(acc.episode_ratio,a.ratio[slots.long()])
    for bad in [cells[cells!=2],torch.tensor([-1])]:
        try:
            probabilities(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Missing task accepted')
    print('PASS')


if __name__=='__main__':
    check()

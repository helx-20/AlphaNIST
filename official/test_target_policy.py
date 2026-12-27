"""Check the exact target, the step-350 boundary, and the difference between exhaustion and actual shortening."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import torch
from target_policy import Adjustment,wrap,AMPS
from steer_policy import IDS
from focus_live import direction


def test():
    torch.set_num_threads(2)
    n=2560
    u=Adjustment.__new__(Adjustment)
    u.a=2
    u.code='vgoal72'
    u.critic=lambda obs:torch.zeros(n,1)
    u.sd=u.risk=u.params=None
    task=torch.tensor(IDS).repeat_interleave(512)
    u.reset(n,task)
    gen=torch.Generator().manual_seed(93215)
    length=torch.randint(1,376,(n,),generator=gen)
    length[:6]=torch.tensor([16,17,375,375,375,375])
    b=torch.randn(n,44,generator=gen)*.00045
    b[:4]=.1
    b[3:5]=0.
    b[5]=.00000001
    b[4,0]=.0015
    actor=SimpleNamespace(output_mean=torch.zeros(n,8),output_std=torch.rand(8,generator=gen).expand(n,8)+.2)
    obs=dict(policy=torch.zeros(n,150),perception=torch.zeros(n,2304))
    raw=torch.randn(n,8,generator=gen)
    ref,_=direction(b)
    expected=raw+actor.output_std*ref.float()
    state=torch.get_rng_state()
    with patch('fork_head.representation',return_value=torch.zeros(n,267)),patch('target_policy.coefficients',return_value=b):
        for t in range(375):
            y=u.adjust(actor,obs,t,(length<=t).long(),raw)
            active=(t<length)&(t<350)
            torch.testing.assert_close(y,torch.where(active[:,None],expected,raw),rtol=0,atol=0)
    assert torch.equal(torch.get_rng_state(),state)
    assert u.first[:6].tolist()==[0,17,17,0,28,0]
    assert u.shadow[0]==.25 and u.cost[0]==.25 and u.cost[2]==350/64.
    exact=length.clamp_max(350)*ref.square().sum(1)/4
    torch.testing.assert_close(u.cost,exact,rtol=0,atol=2.e-12)
    q=u.summary(length)
    assert q['saturated']>sum(v!=0 for v in q['first'])
    assert abs(q['extra']-float((exact-.25).clamp_min(0.).sum()))<1.e-8
    u.reset(n,task)
    assert not any(z.any() for z in (u.shadow,u.cost,u.first,u.live))
    entry=wrap(Path(__file__).with_name('evaluate.py').read_text())
    assert entry.count('from target_policy import Adjustment')==1
    print('PASS 375 actions, target length, no extra draws, exhaustion and restart',sha256(entry.encode()).hexdigest())


if __name__=='__main__':
    test()

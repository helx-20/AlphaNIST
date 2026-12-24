"""CPU checks for runtime isolation, four-way gradient averaging and clipping."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from quad_build import build


def run():
    repo=Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as temp:
        pin=Path(temp)/'quad'
        proof=build(repo,pin,True)
        assert proof==build(repo,pin,False)
        subprocess.run([sys.executable,'-c',"""
from types import SimpleNamespace
import torch
from continuation import restore
from unittest.mock import patch
from pathlib import Path
def check_restore(paths,size):
    def gather(items,path):
        assert len(items)==4
        items[:]=[path if same else 'other' for same in paths]
    runner=SimpleNamespace(is_distributed=True,env=SimpleNamespace(num_envs=4096))
    with patch.object(torch.distributed,'is_initialized',return_value=True),patch.object(torch.distributed,'get_world_size',return_value=size),patch.object(torch.distributed,'all_gather_object',side_effect=gather):
        try:
            restore(runner,Path('continuation.py'),0)
        except ValueError as e:
            return str(e)
        raise AssertionError('unexpected success')
assert 'Expected four' in check_restore([],2)
assert 'Expected run ending' in check_restore([True]*4,4)
for missing in range(4):
    assert 'Different checkpoint paths' in check_restore([i!=missing for i in range(4)],4)
from search_trial import Trial
from flow_hook import Feedback
from quad_watch import discrepancy,audit_before,check
import quad_watch as qw
from pool_schedule import coefficient
from flow_paths import schedule
import pool_runtime,weighted_ppo
for n in (36,4000):
    t=Trial('growplain',74,n)
    assert t.seeds==(74,75,76,77) and t.stem==f'QuadGrowplainS74U{n}'
    assert t.control==t and t.arm=='control' and t.entropy==.006
    assert all(coefficient(n,i)==.006 for i in range(1,n+1))
    for r in range(4):
        fake=SimpleNamespace(index=0,rank=r,cohorts=schedule(n))
        c=fake.cohorts[0]
        assert Feedback.active(fake,c.start)==(r<2)
        assert not Feedback.active(fake,c.at)
class TestGroup:
    def get_rank(self):
        return 0
    def get_world_size(self):
        return 4
    ReduceOp=qw.dist.ReduceOp
    def all_reduce(self,x,op):
        assert op==self.ReduceOp.SUM and x.dtype==torch.float64
        x.add_(torch.arange(1,len(x)+1,dtype=torch.double)*3)
qw.dist=TestGroup()
qw.event=lambda *args:None
actor=torch.nn.Linear(5,2)
critic=torch.nn.Linear(4,1)
alg=SimpleNamespace(actor=actor,critic=critic,pool_update=1,gpu_world_size=4,is_multi_gpu=True,max_grad_norm=.5)
for p in [*actor.parameters(),*critic.parameters()]:
    p.grad=torch.ones_like(p)
refs=audit_before(alg)
def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('wrong gradient was accepted')
reject(lambda:check(alg,refs,1,False))
for m,ref in zip((actor,critic),refs,strict=True):
    torch.testing.assert_close(ref,(1+3*torch.arange(1,len(ref)+1,dtype=torch.double))/4)
    start=0
    for p in m.parameters():
        p.grad.copy_(ref[start:start+p.numel()].reshape(p.shape))
        start+=p.numel()
check(alg,refs,1,False)
reject(lambda:check(alg,refs,1,True))
for m in (actor,critic):
    torch.nn.utils.clip_grad_norm_(m.parameters(),alg.max_grad_norm)
check(alg,refs,20,True)
reject(lambda:check(alg,refs,20,False))
"""],cwd=pin,check=True)
        with (pin/'quad_watch.py').open('ab') as f:
            f.write(b'\n')
        try:
            build(repo,pin,False)
        except AssertionError:
            print('four ranks, two risk collectors, average before clipping and package mutation checked')
            return
        raise AssertionError('mutation accepted')


if __name__=='__main__':
    run()

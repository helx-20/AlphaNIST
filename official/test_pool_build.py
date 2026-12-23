"""Exercise the generated training sources in a fresh interpreter, without GPU jobs."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

from pool_build import build


def run():
    root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as t:
        code=Path(t)/'isolated'
        manifest=build(root,code,True)
        assert manifest==build(root,code,False)
        assert {'timingCalibration53.json','scoreSweep53.json'}<=set(manifest['sha'])
        src=(code/'commit_guard.py').read_text()
        assert 'from pool_split import plan as light_plan' in src
        assert 'from pool_clone import MixedClone as Clone' in src
        assert 'target.tickets.record(ticks,scores,p)' in src
        assert 'target.before(ticks,slots,lineage,w,cover.root,tree_age)' in src
        assert 'w = lineage*target.draw.ratio[slots] if joint' not in src
        assert 'if joint else None' in src
        assert '(task[s,None]==task[group])' not in (code/'light_split.py').read_text()
        env=dict(os.environ,PYTHONPATH=str(code),CUDA_VISIBLE_DEVICES='')
        subprocess.run([sys.executable,'-c',CHECK],cwd=code,check=True,env=env)


CHECK="""
from types import SimpleNamespace as NS
import torch
from search_trial import Trial
from temporal_rank import parameters
from pool_split import plan,Tickets
from pool_runtime import PoolTarget
from light_split import LightAudit,transfer


torch.set_num_threads(1)
from pool_schedule import before_update,coefficient,OPEN,equal_state
from five_banks import OFFICIAL
from search_trial import START
assert START==OFFICIAL
for n in [36,5000]:
    a=Trial('pooltree',66,n)
    b=Trial('poolplain',66,n)
    fake=NS(pool_update=0,entropy_coef=.006)
    coefs=[]
    for i in range(1,n+1):
        before_update(fake,b,i*32)
        coefs.append(fake.entropy_coef)
    c=24 if n==36 else 4000
    assert coefs==[.006]*c+[0.]*(n-c)
    assert a.control==b and a.arm=='tree' and b.arm=='control' and a.entropy==b.entropy==.006
for args in [('poolplain',66,1000),('pooltree',68,5000),('poolplain',66,6000),('pooltree',66,1000,1000)]:
    try:
        Trial(*args)
    except AssertionError:
        continue
    raise AssertionError('invalid setup accepted')
assert set(parameters())=={'safety','timing'}
N=4096
target=PoolTarget.__new__(PoolTarget)
target.tickets=Tickets()
target.trace=torch.empty((32,6),dtype=torch.float64)
target.lanes=torch.arange(1,N+1)
target.draw=NS(tick=0,ratio=torch.linspace(.2,2.096,262144))
slots=torch.arange(N)*64+63
indices=slots.int()
target.acc=NS(_sampler=NS(indices=NS(torch=indices),state_ids=NS(torch=slots)))
root=torch.arange(N)
w=torch.ones(N)
task=torch.arange(N)%4
task[:103]=4
score=torch.linspace(1.,0.,N,dtype=torch.float64)
coin=torch.Generator().manual_seed(82)
audit=LightAudit(N,'cpu','unused','softtime')
for t in range(32):
    age=torch.full((N,),t)
    if t and not t%8:
        p=plan(task,age,w,score,coin)
        audit.inspect(p)
        target.tickets.record(t,score,p)
        ids=audit.open(t,task,age,score,w,p,slots)
        src=p.src[p.owner]
        for a in (slots,indices,root,task):
            a[p.dst]=a[src]
        transfer(w,torch.zeros_like(root),p)
        audit.check_transfer(w,ids,slots)
    mass=w*target.draw.ratio[slots]
    target.before(t,slots,w,mass,root,age)
    assert target.trace[t,4]==mass.double().sum()
tickets=target.tickets.data(32)
assert len(tickets['moves'])==audit.counts[:,4].sum()
assert torch.equal(slots,root*64+63) and target.draw.tick==32
assert int(audit.counts[:,4].sum())>100 and target.trace.shape==(32,6)
print('GLOBAL_PIN_OK',len(tickets['moves']))
"""


if __name__=='__main__':
    run()

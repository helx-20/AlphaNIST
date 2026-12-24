"""Test all four table boundaries, the first new post-update draw and unchanged PPO settings."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from frequent_build import build,SOURCE

CHECKS="""
from types import SimpleNamespace
import torch
from flow_draw import Evolving
from flow_hook import Feedback
from flow_paths import schedule
from grow_source import PARENTS
from pool_schedule import before_update
from search_trial import Trial


def rejects(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('invalid experiment allowed')


torch.set_num_threads(2)
torch.manual_seed(81)
for n,spacing,last in [(72,512,64),(5000,32000,4000)]:
    t=Trial('growplain',70,n)
    assert t.stem==f'SearchFrequentplainS70U{n}' and t.arm=='control'
    assert t.seeds==(70,71) and t.control==t and t.entropy==.006
    for bad in [('growtree',70,n),('growplain',68,n),('growplain',70,36),('growplain',70,n-1)]:
        rejects(Trial,*bad)
    alg=SimpleNamespace(pool_update=0,entropy_coef=.006)
    for i in range(1,n+1):
        before_update(alg,t,i*32)
        assert alg.entropy_coef==(.006 if i<=last else 0.)
    cohorts=schedule(n)
    assert len(cohorts)==4
    cells=torch.arange(262144)%5
    draw=Evolving(cells,760070,torch.rand(len(cells),dtype=torch.float64))
    slot=draw.draw(4096)
    assert draw.total==4096
    for j,c in enumerate(cohorts):
        assert c.at==spacing*(j+1) and c.start>spacing*j and c.stop==c.at-350
        assert (c.duration,c.reserve)==((128,32) if n==72 else (16000,1600))
        cache=draw.buffer.clone()
        draw.tick=c.at
        draw.change(c.at,torch.rand(len(cells),dtype=torch.float64))
        got=draw.draw(123)
        assert torch.equal(got,torch.searchsorted(draw.cdf,cache[:123],right=True))
        for k in range(j+1):
            for extra in (0,1):
                born=cohorts[k].at+extra
                expected=(draw.p/draw.tables[k+extra]).float()[slot]
                assert torch.equal(draw.mass(slot,torch.full_like(slot,born*4096)),expected)
    f=SimpleNamespace(index=4,observed=-1,net=None,draw=draw,cohorts=cohorts,rank=0,state='test')
    Feedback.finish(f)
    f.index=3
    rejects(Feedback.finish,f)
"""


def test():
    repo=Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/'fast'
        r=build(repo,dest,True)
        assert r['source']==SOURCE and r==build(repo,dest,False)
        subprocess.run([sys.executable,'-c',CHECKS],cwd=dest,env=dict(os.environ,PYTHONPATH=str(dest)),check=True)


if __name__=='__main__':
    test()
    print('64k restart, four non-overlapping updates and exact carry-over of active weights passed')

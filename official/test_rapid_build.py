"""Check the same parent, seed stream, 4,000 entropy updates and four table transitions."""
from pathlib import Path
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from rapid_build import ALLOWED,PREVIOUS,build
from reach_build import build as regular
from test_reach_parent import fake

TEST="""
import torch
from types import SimpleNamespace
from more_plan import AGES,PARENTS,PILOT,UPDATES,SEEDS
from search_trial import Trial
from pool_schedule import before_update
from flow_draw import Evolving
from flow_paths import schedule
from pathlib import Path
from flow_hook import schedule as same_schedule
assert same_schedule is schedule
assert AGES==(73000,74000,75000,76000) and SEEDS==(74,75) and (PILOT,UPDATES)==(72,4000)
assert list(PARENTS)==['growplain']
for n,steps in [(72,[512,1024,1536,2304]),(4000,[32000,64000,96000,128000])]:
    t=Trial('growplain',74,n)
    assert t.arm=='control' and t.stem=='SearchRapidplainS74U'+str(n)
    alg=SimpleNamespace(pool_update=0,entropy_coef=.006)
    for i in range(1,n+1):
        before_update(alg,t,32*i)
        assert alg.entropy_coef==.006
    assert [c.at for c in schedule(n)]==steps
    torch.manual_seed(102)
    rng=Evolving(torch.arange(262144)%5,760074,torch.rand(262144,dtype=torch.float64))
    slot=rng.draw(4096)
    for i,c in enumerate(schedule(n)):
        assert 0<=c.start<c.at
        if i: assert c.start>steps[i-1]
        rng.tick=c.at
        rng.change(c.at,torch.rand(262144,dtype=torch.float64))
        for dt in (0,1):
            assert torch.equal(rng.mass(slot,torch.full_like(slot,(c.at+dt)*4096)),
                               (rng.p/rng.tables[i+dt]).float()[slot])
        if i==3:
            assert rng.order[-1]==rng.total and not rng.draws[-1].any() and c.at==32*n
        else:
            rng.draw(17)
for args in [('growtree',74,72),('growplain',72,4000),('growplain',74,36),('growplain',74,5000)]:
    try: Trial(*args)
    except AssertionError: continue
    raise AssertionError(args)
"""


def test():
    repo=Path(__file__).resolve().parents[1]
    row=dict(fake('growplain',72),code=PREVIOUS)
    raw=json.dumps(row).encode()
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/'rapid'
        info=build(repo,dest,raw,True)
        other=regular(repo,Path(tmp)/'regular',raw,True)
        assert info==build(repo,dest,raw,False) and info['anchors']==other['anchors']
        assert {p for p,v in info['sha'].items() if v!=other['sha'][p]}==ALLOWED
        subprocess.run([sys.executable,'-c',TEST],cwd=dest,check=True,env={**os.environ,'PYTHONPATH':str(dest)})
        for wrong in [dict(row,code='0'*40),dict(row,entropy_off=1),dict(fake('growtree',72),code=PREVIOUS)]:
            try:
                build(repo,dest,json.dumps(wrong).encode(),False)
            except AssertionError:
                continue
            raise AssertionError('parent')
    print('Matched 72k restart and four open refits checked')


if __name__=='__main__':
    test()

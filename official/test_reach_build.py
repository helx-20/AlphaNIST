"""Rebuild each trajectory and exercise every update and entropy transition on CPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from reach_build import build
from reach_parent import METHODS
from test_reach_parent import fake

CASES="""
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from search_trial import Trial
from pool_schedule import before_update,coefficient
from reach_parent import phase,METHODS
from pool_catalog import score_table
import pool_runtime

m,k=sys.argv[1],int(sys.argv[2])
cfg=phase(k)
s=cfg['first']
open_only=m!='flatplain' and k>=72
budget=4000 if open_only else 5000
if m=='flatplain':
    import wider_plan as plan
    from flat_source import law
    import catalog_hook
    p,q=score_table(torch.arange(262144)%5,torch.ones(262144,dtype=torch.float64))
    assert torch.all(q==1./262144)
else:
    import more_plan as plan
    import flow_hook,flow_fit
    from flow_paths import schedule
    from flow_draw import Evolving
    from grow_source import PARENTS
    assert plan.PARENTS is PARENTS
    assert Path(flow_fit.__file__).read_text().count('SEED+'+str(cfg['offset'])+'+cohort.at')==2
    torch.manual_seed(101)
    rng=Evolving(torch.arange(262144)%5,s+760000,torch.rand(262144,dtype=torch.float64))
    slot=rng.draw(4096)
    for i,c in enumerate(schedule(budget)):
        rng.tick=c.at
        rng.change(c.at,torch.rand(262144,dtype=torch.float64))
        for dt in (0,1):
            assert torch.equal(rng.mass(slot,torch.full_like(slot,(c.at+dt)*4096)),
                               (rng.p/rng.tables[i+dt]).float()[slot])
        if open_only and i==1:
            assert rng.order[-1]==rng.total and not rng.draws[-1].any()
        else:
            rng.draw(327)
assert list(plan.PARENTS)==[m] and plan.NAME==m and plan.SEEDS==(s,s+1)
assert plan.AGES==tuple(range(1000*(k+1),1000*(k+1)+budget,1000))
assert plan.START==plan.RECEIPT['actor']
assert plan.UPDATES==budget
for n in (36,budget):
    t=Trial(m,s,n)
    assert t.entropy==.006 and t.seeds==(s,s+1)
    assert t.stem==f'Search{m.capitalize()}S{s}U{n}' and (t.arm=='tree')==(m=='growtree')
    if m!='flatplain':
        assert [c.at for c in schedule(n)]==([512,1152 if open_only else 1024] if n==36 else [64000,128000])
    alg=SimpleNamespace(pool_update=0,entropy_coef=.006)
    for i in range(1,n+1):
        before_update(alg,t,32*i)
        assert alg.entropy_coef==(.006 if open_only or i<=(24 if n==36 else 4000) else 0.)
for args in [(m,s-2,36),(m,s+2,budget),(m,s,9000-budget),(m,s,7000),*( (x,s,budget) for x in METHODS if x!=m)]:
    try:
        Trial(*args)
    except AssertionError:
        continue
    raise AssertionError(args)
print(m,k,plan.SEEDS)
"""


def test():
    repo=Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        for k in (68,72,76):
            for m in METHODS:
                e=fake(m,k)
                content=json.dumps(e).encode()
                folder=Path(tmp)/(m+str(k))
                z=build(repo,folder,content,True)
                assert z==build(repo,folder,content,False)
                subprocess.run([sys.executable,'-c',CASES,m,str(k)],check=True,cwd=folder,
                               env=dict(os.environ,PYTHONPATH=str(folder)))
                raw=(folder/'reach.json').read_bytes()
                (folder/'reach.json').write_bytes(raw+b' ')
                try:
                    build(repo,folder,content,False)
                except AssertionError:
                    continue
                raise AssertionError('mutated source passed')


if __name__=='__main__':
    test()

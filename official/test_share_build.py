"""Check immutable code, eligibility, first probabilities, refresh boundaries and loss-weight lookup."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from share_build import build
from share_spec import choose,identify,ORDER,CONTROL,SHARES,TABLE,RATIO,SCREEN,ROUNDS,FRESH,PILOT

CHECKS="""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import torch

from search_trial import Trial
from pool_schedule import before_update
from pool_catalog import SIZE,WIDTH,score_table,check,location
from state_risk import load,digest
from target_training import fingerprint

name,ss,first,ratio,root=sys.argv[1:]
shares=json.loads(ss)
torch.set_num_threads(4)
torch.manual_seed(860)
for s,n in [(200,36),(202,5000),(204,5000),(206,5000),(208,5000)]+([(142,5000),(144,5000)] if shares else []):
    t=Trial(name,s,n)
    assert t.seeds==(s,s+1) and t.control==t and t.arm=='control'
    assert t.stem==f'Search{name.capitalize()}S{s}U{n}' and t.entropy==.006
    alg=SimpleNamespace(pool_update=0,entropy_coef=.006)
    for i in range(1,n+1):
        before_update(alg,t,32*i)
        assert alg.entropy_coef==(.006 if i<=(24 if n==36 else 4000) else 0.)
bad=[(name,s,n) for s,n in [(66,5000),(146,5000),(148,5000),(200,5000),(142,36),(201,36),(208,36)]]
bad.extend((m,202,5000) for m in ('histplain','flatplain','flowplain','flowtree','quarterplain','rampplain') if m!=name)
if not shares:
    bad.extend((name,s,5000) for s in (142,144))
for args in bad:
    try:
        Trial(*args)
    except AssertionError:
        pass
    else:
        raise AssertionError(args)
if root:
    b=check(Path(root),'7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4')
    cells=b['cells']
    f=location(Path(root))/'reference.pt'
    assert digest(f)=='242054cd0010fae58c48d80e89ff604fa877b1950a543c9a50cad11d20882d1a'
    risk=load(f)['scores']
    if name=='flatplain':
        risk=torch.ones_like(risk)
    p,q=score_table(cells,risk)
    assert fingerprint([p,q])==first and fingerprint([(p/q).float()])==ratio
else:
    cells=torch.arange(SIZE)%35
    risk=torch.rand(SIZE,dtype=torch.float64)
if shares:
    from pool_catalog import MIXTURE
    from flow_draw import Evolving
    from flow_paths import schedule
    import flow_hook,pool_runtime
    assert list(MIXTURE)==shares
    t=cells%5
    p=.2/torch.bincount(t)[t].double()
    for n,ticks in ((36,[512,1024]),(5000,[64000,128000])):
        assert [c.at for c in schedule(n)]==ticks
        f=Evolving(cells,760142,risk)
        a=f.draw(WIDTH)
        assert torch.equal(f.p,p)
        expected=[]
        for j,alpha in enumerate(shares):
            if not j:
                s=risk
            else:
                s=torch.rand(SIZE,dtype=torch.float64)
                s[0]=0.
                f.tick=ticks[j-1]
                cached=f.buffer.clone()
                f.change(f.tick,s)
            q=(1.-alpha)/SIZE+alpha*s/s.sum()
            expected.append(q)
            assert torch.equal(f.tables[j],q)
            assert torch.equal(f.ratios[j],(p/q).float())
            assert ((p/q).max()*4/3)<2.8
            if j:
                cdf=q.cumsum(0)
                cdf[-1]=1.
                z=f.draw(WIDTH-3)
                assert torch.equal(z,torch.searchsorted(cdf,cached[:len(z)],right=True))
                for k in range(j):
                    for extra in (0,1):
                        r=torch.full_like(a,(ticks[k]+extra)*WIDTH)+torch.arange(WIDTH)
                        assert torch.equal(f.mass(a,r),(p/expected[k+extra]).float()[a])
        assert f.at==ticks and f.order==[WIDTH,WIDTH*2-3]
        for version in (-1,3,True):
            try:
                score_table(cells,risk,version)
            except AssertionError:
                pass
            else:
                raise AssertionError(version)
print(name,first[:8],ratio[:8],bool(root))
"""


def test(root=''):
    import json
    assert SCREEN==(142,144) and ROUNDS==((202,204),(206,208)) and PILOT==200
    pick=lambda a,b,c:choose(dict(zip(ORDER,(a,b,c),strict=True)))
    assert pick([0,0],[-1,1],[-1,-5]) is None
    assert pick([1,0],[0,1],[1,0])=='histplain'
    assert pick([0,0],[2,-1],[1,0])=='quarterplain'
    assert pick([-1,1],[0,0],[2,-1])=='rampplain'
    repo=Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        for m in (*ORDER,CONTROL):
            for s in FRESH:
                assert identify(m,s,5000)==f'Search{m.capitalize()}S{s}U5000'
            dest=Path(tmp)/m
            r=build(repo,dest,m,True)
            assert r==build(repo,dest,m,False)
            subprocess.run([sys.executable,'-c',CHECKS,m,json.dumps(SHARES.get(m)),TABLE[m],RATIO[m],root],
                           env=dict(os.environ,PYTHONPATH=str(dest)),cwd=dest,check=True)


if __name__=='__main__':
    test(*sys.argv[1:])
    print('Four builds, all seed restrictions, schedules, cached draws and weights passed')

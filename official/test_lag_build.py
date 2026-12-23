"""Use the first refit from both donor tapes, keeping the endpoint policy and optimizer fixed."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from lag_build import build,NAME,COOLED,LATER,PRIOR,ACTOR,original

CODE="""
from pathlib import Path
from types import SimpleNamespace
import torch
from pool_schedule import before_update
from pool_runtime import PoolTarget,PoolStarts
from pool_catalog import check
from grow_source import PARENTS,first_batch,parent_risk,before_reset,REFERENCE
from grow_source import check_law,verify_origin
from target_training import fingerprint
from state_risk import digest
from search_trial import Trial
from state_risk import load

assert PARENTS[name]['actor'].startswith('c5a07719')
for n in (40,1000):
    t=Trial(name,68,n)
    assert t.entropy==entropy and t.control==t and t.arm=='control'
    assert t.seeds==(68,69) and t.stem=='Search'+name.capitalize()+'S68U'+str(n)
    a=SimpleNamespace(entropy_coef=t.entropy,pool_update=0)
    for j in range(1,n+1):
        before_update(a,t,j*32)
        assert a.entropy_coef==entropy and a.pool_update==j
for bad in [(name,66,40),(name,68,7000),('growplain',68,1000),('flatplain',68,40),('growtree',68,40)]:
    try:
        Trial(*bad)
    except AssertionError:
        continue
    raise AssertionError()

assert PARENTS[name]['actor']==actor and all(PARENTS[name][k]==v for k,v in prior.items())
if root:
    from pool_runtime import BANK
    torch.set_num_threads(4)
    shared=check(Path(root),BANK)
    r=parent_risk(Path(donor) if donor else Path(root),name,REFERENCE)
    assert r['summary']['at']==64000
    cells=shared['cells'].long()
    for seed in (68,69):
        d=PoolStarts(cells,seed+760000,r['scores'])
        check_law(name,d.p,d.q,d.ratio)
        target=SimpleNamespace(draw=d,proposal=dict(global_mass=.5),seed=seed)
        before_reset(target,name,r['model'])
        assert target.proposal['risk']==prior['risk']
        slots=d.draw(4096)
        target.first=slots.clone()
        d.requests.append(torch.stack((torch.arange(4096),slots),1).int())
        mass=d.mass(slots,slots)
        first_batch(target,slots,slots*0+1,mass,slots*0)
        u=torch.rand(65536,dtype=torch.float64,generator=torch.Generator().manual_seed(760000+seed))[:4096]
        assert torch.equal(u,d.tape[0][:4096])
        if history:
            source=PARENTS[name]
            path=Path(history)/'target20'/'search'/source['job']/f'control-{seed-2}.pt'
            assert digest(path)==source['records'][seed-68]
            raw=load(path)
            tape=raw['draw_summary']
            assert tape['after']==[64000,128000] and len(tape['versions'])==3
            base,a,b=tape['versions']
            assert torch.equal(a,d.q) and torch.equal(raw['p'],d.p)
            assert not torch.equal(a,base) and not torch.equal(a,b)
            assert fingerprint([d.p,b])==later
            x,y=[torch.searchsorted(q.cumsum(0),u,right=True) for q in (a,b)]
            assert torch.equal(x,slots) and not torch.equal(x,y)
            assert torch.equal(mass,(raw['p']/a).float()[x])
            assert fingerprint([(raw['p']/b).float()])=='52925c8f3a23dc000054e36dbf025233d13fba406d196c65caa4da10d44863c0'
            print(seed,'same_slot',int((x==y).sum()),'tv',.5*float((a-b).abs().sum()))
            del raw,tape
        wrong=mass.clone()
        wrong[0]*=.5
        try:
            first_batch(target,slots,slots*0+1,wrong,slots*0)
        except AssertionError:
            pass
        else:
            raise AssertionError('wrong weights')
"""


def test(root='',donor='',history='',repo=''):
    repo=Path(repo) if repo else Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        d=Path(tmp)/'trial'
        before=original(repo)
        x=build(repo,d,NAME,True)
        assert x['source']==COOLED and x['entropy']==0. and x==build(repo,d,NAME,False)
        for k,b in before.items():
            if k!='grow_source.py':
                assert (d/k).read_bytes()==b.replace(b'growplain',NAME.encode())
        prefix=(f'name={NAME!r}\nentropy=0.\nroot={root!r}\ndonor={donor!r}\nhistory={history!r}\n'
                f'prior={PRIOR!r}\nactor={ACTOR!r}\nlater={LATER!r}\n')
        subprocess.run([sys.executable,'-c',prefix+CODE],cwd=d,env=dict(os.environ,PYTHONPATH=str(d)),check=True)
        p=d/'grow_source.py'
        p.write_text(p.read_text().replace("d['versions'][1]","d['versions'][2]"))
        try:
            build(repo,d,NAME,False)
        except AssertionError:
            pass
        else:
            raise AssertionError('later table substituted')


if __name__=='__main__':
    test(*sys.argv[1:])
    print('prior reset table checked')

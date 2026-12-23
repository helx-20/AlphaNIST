"""Check all PPO update coefficients, the parent binding, the draw law and first reset weights."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from match_build import build,KINDS,COOLED

CODE="""
from pathlib import Path
from types import SimpleNamespace
import torch
from pool_schedule import before_update
from pool_runtime import PoolTarget,PoolStarts
from pool_catalog import check
from grow_source import PARENTS,first_batch,parent_risk,before_reset,REFERENCE
from flat_source import law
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
if root:
    from pool_runtime import BANK
    root=Path(root)
    bank=check(root,BANK)
    r=parent_risk(Path(donor) if donor else root,name,REFERENCE)
    torch.set_num_threads(2)
    cells=bank['cells'].long()
    for seed in (68,69):
        d=PoolStarts(cells,seed+760000,r['scores'])
        law(d.p,d.q,d.ratio)
        assert not torch.all(d.ratio==1) and not torch.equal(d.p,d.q)
        a=SimpleNamespace(draw=d,proposal=dict(global_mass=0.),seed=seed)
        before_reset(a,name,r['model'])
        ids=d.draw(4096)
        a.first=ids.clone()
        d.requests.append(torch.stack((torch.arange(4096),ids),1).int())
        ones=torch.ones_like(ids)
        w=d.mass(ids,ids)
        first_batch(a,ids,ones,w,ones*0)
        assert torch.equal(ids,(d.tape[0][:4096]*262144).long())
        for vals in [(ids,ones,torch.ones_like(w),ones*0),(ids.roll(1),ones,w,ones*0),(ids,ones,w,ones)]:
            try:
                first_batch(a,*vals)
            except AssertionError:
                continue
            raise AssertionError()
        assert not d.at and not d.order
"""


def test(root='',donor=''):
    repo=Path(__file__).resolve().parents[1]
    normalized=[]
    for name,entropy in KINDS.items():
        with TemporaryDirectory() as tmp:
            d=Path(tmp)/'program'
            data=build(repo,d,name,True)
            assert data==build(repo,d,name,False) and data['source']==COOLED
            assert 'self.cohorts=[]' in (d/'flow_hook.py').read_text()
            normalized.append({k:(d/k).read_text().replace(name,'arm') for k in data['sha']})
            prefix=f'name={name!r}\nentropy={entropy}\nroot={str(root)!r}\ndonor={str(donor)!r}\n'
            subprocess.run([sys.executable,'-c',prefix+CODE],cwd=d,env=dict(os.environ,PYTHONPATH=str(d)),check=True)
    a,b=normalized
    assert a.keys()==b.keys()
    assert {k for k in a if a[k]!=b[k]}=={'flow_hook.py','pool_schedule.py','search_trial.py'}


if __name__=='__main__':
    test(*sys.argv[1:])
    print('uniform restart from the same refreshed policy checked')

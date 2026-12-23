"""Test the complete equal-budget schedule, the uniform CDF boundary and the 58k parent."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from flat_build import build,screening

CHECKS="""
from types import SimpleNamespace
import torch
from pool_schedule import before_update
from pool_runtime import PoolTarget,START
from search_trial import Trial
from catalog_draw import Adaptive
import flat_source as flat
from target_training import fingerprint

torch.set_num_threads(2)
def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('bad state accepted')

assert START==flat.START and flat.NAME=='flatplain'
for n,stop in ((60,48),(7000,6000)):
    t=Trial(flat.NAME,68,n)
    assert t.stem==f'SearchFlatplainS68U{n}' and t.seeds==(68,69)
    assert t.control==t and t.arm=='control'
    alg=SimpleNamespace(pool_update=0,entropy_coef=t.entropy)
    for i in range(1,n+1):
        before_update(alg,t,i*32)
        assert alg.entropy_coef==(.006 if i<=stop else 0.)
for args in ((flat.NAME,66,7000),(flat.NAME,68,5000),(flat.NAME,68,40),
             ('histplain',68,7000),('growplain',68,7000),('histtree',68,7000)):
    reject(Trial,*args)
cells=torch.arange(262144)%5
a=Adaptive(cells,760068,torch.ones_like(cells,dtype=torch.float64))
flat.TABLE=fingerprint([a.p,a.q])
flat.RATIO=fingerprint([a.ratio])
a.buffer=torch.arange(4096,dtype=torch.float64)/262144.
a.buffer[-1]=1.-2.**-53
a.tape=[a.buffer.clone()]
ids=a.draw(4096)
assert ids[0]==0 and ids[-1]==262143 and ids[4094]==4094
a.requests=[torch.stack((torch.arange(4096),ids),1).int()]
target=SimpleNamespace(seed=68,draw=a,method=flat.NAME,mode='control',first=ids.int())
w=a.ratio[ids]
v=torch.ones_like(w)
age=torch.zeros_like(ids)
flat.before_first(target,ids,v,w,age)
reject(flat.before_first,target,ids,v,w.roll(1),age)
reject(flat.before_first,target,ids.roll(1),v,w,age)
reject(flat.before_first,target,ids,v,w,age+1)
reject(flat.before_first,target,ids,v*2,w,age)
q=a.q.clone()
q[0]+=1.e-10
q[-1]-=1.e-10
reject(flat.law,a.p,q,(a.p/q).float())
reject(flat.law,a.p.roll(1),a.q,a.ratio)
"""


def test():
    repo=Path(__file__).resolve().parents[1]
    base=screening(repo,'history')
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/'flat'
        assert build(repo,dest,True)==build(repo,dest,False)
        assert {k for k in base if (dest/k).read_bytes()!=base[k]}=={
            'pool_schedule.py','pool_runtime.py','search_trial.py','commit_guard.py'}
        subprocess.run([sys.executable,'-c',CHECKS],cwd=dest,env=dict(os.environ,PYTHONPATH=str(dest)),check=True)


def archived(root):
    import torch
    from catalog_state import FLAT,BANK
    from catalog_transfer import lookup
    from pool_catalog import check,score_table
    from flat_source import law,origin,NAME,TABLE,LR
    torch.set_num_threads(2)
    d=check(root,BANK)
    cells=d['cells']
    p,q=score_table(cells,torch.ones_like(cells,dtype=torch.float64))
    law(p,q,(p/q).float())
    path,v=lookup(root,NAME,58000)
    assert v['method']==NAME and v['history']==[] and v['lr']==LR
    assert origin(path)==v['model']['sha'] and TABLE==FLAT


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        archived(Path(sys.argv[1]))
    print('FLAT_BUILD_OK')

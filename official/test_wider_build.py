"""Test the complete equal-budget schedule, the uniform CDF boundary and the 64k parent."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import json
from flat_build import files
from wider_build import build
from finish_lock import UNIFORM,FLAT_RATIO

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
for n,stop in ((36,24),(5000,4000)):
    t=Trial(flat.NAME,70,n)
    assert t.stem==f'SearchFlatplainS70U{n}' and t.seeds==(70,71)
    assert t.control==t and t.arm=='control'
    alg=SimpleNamespace(pool_update=0,entropy_coef=t.entropy)
    for i in range(1,n+1):
        before_update(alg,t,i*32)
        assert alg.entropy_coef==(.006 if i<=stop else 0.)
for args in ((flat.NAME,66,7000),(flat.NAME,68,5000),(flat.NAME,68,40),
             ('histplain',68,7000),('growplain',68,7000),('histtree',68,7000)):
    reject(Trial,*args)
cells=torch.arange(262144)%5
a=Adaptive(cells,760070,torch.ones_like(cells,dtype=torch.float64))
flat.TABLE=fingerprint([a.p,a.q])
flat.RATIO=fingerprint([a.ratio])
a.buffer=torch.arange(4096,dtype=torch.float64)/262144.
a.buffer[-1]=1.-2.**-53
a.tape=[a.buffer.clone()]
ids=a.draw(4096)
assert ids[0]==0 and ids[-1]==262143 and ids[4094]==4094
a.requests=[torch.stack((torch.arange(4096),ids),1).int()]
target=SimpleNamespace(seed=70,draw=a,method=flat.NAME,mode='control',first=ids.int())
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
    base=files(repo)
    receipt=repo/'official'/'uniformParent69.json'
    example=dict(stem='SearchFlatplainS68U7000',code='cc8ef9b1c1864d24b62cc0d88bd07f7f26bdcb07',
                 age=64000,entropy_on=6000,entropy_off=0,table=UNIFORM,ratio=FLAT_RATIO,solver_faults=0,
                 observations=11272323072,optimizer_steps=1280020,lr=.0001,sha='a'*64,prefix='b'*64,
                 release='c'*64,pilot='d'*64)
    doc=receipt.read_bytes() if receipt.exists() else json.dumps(example).encode()
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/'flat'
        assert build(repo,dest,True,doc)==build(repo,dest,False,doc)
        assert {k for k in base if (dest/k).read_bytes()!=base[k]}=={
            'pool_schedule.py','pool_runtime.py','search_trial.py','flat_source.py'}
        subprocess.run([sys.executable,'-c',CHECKS],cwd=dest,env=dict(os.environ,PYTHONPATH=str(dest)),check=True)


def archived(root):
    import torch
    from flat_state import BANK
    from wider_lock import read
    from wider_plan import RECEIPT,TABLE,START,LR
    from pool_catalog import check,score_table
    from flat_source import law
    torch.set_num_threads(2)
    d=check(root,BANK)
    cells=d['cells']
    p,q=score_table(cells,torch.ones_like(cells,dtype=torch.float64))
    law(p,q,(p/q).float())
    v=read(root)
    assert v==RECEIPT and START==v['sha'] and LR==v['lr'] and TABLE==UNIFORM


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        archived(Path(sys.argv[1]))
    print('WIDER_BUILD_OK')

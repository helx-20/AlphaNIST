"""Check entropy, parent separation, reset weights at refresh boundaries and first mid-run scorer."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import json
from more_build import build,files
from cool_build import original
from test_finish_build import synthetic

CHECKS="""
from types import SimpleNamespace
import torch
import grow_source as proof
from flow_draw import Evolving
from flow_paths import schedule
from flow_hook import Feedback
from pool_runtime import PoolTarget
from pool_schedule import before_update
from search_trial import Trial


def rejects(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('bad state was accepted')


for method in ('growplain','growtree'):
    for n,window in ((36,16),(5000,2000)):
        t=Trial(method,70,n)
        assert t.stem==f'Search{method.capitalize()}S70U{n}' and t.seeds==(70,71)
        assert (t.arm=='tree')==method.endswith('tree') and t.control.name=='growplain'
        alg=SimpleNamespace(pool_update=0,entropy_coef=.006)
        for i in range(1,n+1):
            before_update(alg,t,i*32)
            assert alg.entropy_coef==(.006 if i<=(24 if n==36 else 4000) else 0.)
        cohorts=schedule(n)
        assert [c.at for c in cohorts]==[window*i*32 for i in (1,2)]
        assert all(c.start>=i*window*32 for i,c in enumerate(cohorts))
    for pair in ((66,5000),(68,5000),(70,7000),(68,36),(70,60),(180,36)):
        rejects(Trial,method,*pair)
rejects(Trial,'flowplain',70,5000)
assert proof.PARENTS['growplain']['actor']!=proof.PARENTS['growtree']['actor']

torch.set_num_threads(2)
torch.manual_seed(94)
cells=torch.arange(262144)%5
a=Evolving(cells,760070,torch.rand(len(cells),dtype=torch.float64))
model=torch.nn.Linear(3,3).eval()
stamp=proof.signature(model.state_dict())
key='synthetic'
proof.PARENTS[key]=dict(model=stamp,risk='risk',table=proof.fingerprint([a.p,a.q]),
                       ratio=proof.fingerprint([a.ratio]))
target=SimpleNamespace(seed=70,draw=a,proposal={})
rejects(proof.before_reset,target,'growtree',model.state_dict())
proof.before_reset(target,key,model.state_dict())
ids=a.draw(4096)
a.requests=[torch.stack((torch.arange(4096),ids),1).int()]
target.first=ids.int()
w=a.ratio[ids]
age=torch.zeros_like(ids)
proof.first_batch(target,ids,torch.ones_like(w),w,age)
rejects(proof.first_batch,target,ids,torch.ones_like(w),w.roll(1),age)
rejects(proof.first_batch,target,ids.roll(1),torch.ones_like(w),w,age)
rejects(proof.check_law,key,a.p,a.q.roll(1),a.ratio)
feedback=SimpleNamespace(index=0,observed=-1,rank=0,net=model,state=stamp,cohorts=cohorts)
x=torch.randn(4096,3)
rejects(proof.first_score,feedback,torch.nn.Linear(3,3),8,model(x))
proof.first_score(feedback,model,8,model(x))
for i,c in enumerate(cohorts):
    tick=a.tick=c.at
    a.change(tick,torch.rand(len(cells),dtype=torch.float64))
    feedback.index+=1
    feedback.state='invalid'
    rejects(proof.first_score,feedback,model,tick,model(x))
    feedback.state=stamp
    proof.first_score(feedback,model,tick,model(x))
    a.draw(55)
    for j,b in enumerate(cohorts[:i+1]):
        for dt in (0,1):
            v=(a.p/a.tables[j+dt]).float()[ids]
            assert torch.equal(v,a.mass(ids,torch.full_like(ids,(b.at+dt)*4096)))
assert feedback.observed==2
device=torch.device('cpu')
draw=lambda obs:torch.randn((4096,8),device=device)
state=torch.get_rng_state()
expected=draw(None)
end=torch.get_rng_state()
torch.set_rng_state(state)
got=proof.first_draw(draw,None,70,0,device)
assert torch.equal(got,expected) and torch.equal(end,torch.get_rng_state())
"""


def test():
    repo=Path(__file__).resolve().parents[1]
    base,source=original(repo,'reclose')
    real=repo/'official'/'finishParents65.json'
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/'more'
        if real.exists():
            report=build(repo,dest,True)
            assert report['source']==source and report==build(repo,dest,False)
        else:
            data,parent=files(repo,json.dumps(synthetic()).encode())
            assert parent==source
            for name,body in data.items():
                (dest/name).parent.mkdir(parents=True,exist_ok=True)
                (dest/name).write_bytes(body)
        assert {k for k,v in base.items() if (dest/k).read_bytes()!=v}=={
            'grow_source.py','pool_schedule.py','pool_runtime.py','search_trial.py',
            'flow_paths.py','flow_fit.py','flow_hook.py'}
        body=(dest/'flow_fit.py').read_text()
        assert body.count('SEED+320000+cohort.at')==2
        subprocess.run([sys.executable,'-c',CHECKS],cwd=dest,
                       env=dict(os.environ,PYTHONPATH=str(dest)),check=True)


if __name__=='__main__':
    test()
    print('64k restart schedule, draw weights and risk updates passed')

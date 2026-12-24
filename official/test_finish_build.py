"""Check both parent bindings, all six proposals, pre-split scoring and all entropy steps."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from finish_build import files,build
from finish_lock import TRIALS,ORIGINS,expand,GROW


def rejects(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('invalid configuration accepted')


def synthetic():
    def fake(x):
        return hashlib.sha256(x.encode()).hexdigest()
    out={}
    for m in ORIGINS:
        out[m]=dict(source=m,job=f'Search{m.capitalize()}S68U7000',age=64000,at=192000,code=GROW,
                    lr=5.e-5,records=[fake(m+str(i)) for i in (68,69)],
                    **{k:fake(m+k) for k in ('actor','model','risk','scores','table','ratio','audit','prefix')})
    return out


CODE="""
from types import SimpleNamespace
from pathlib import Path
import torch
from pool_schedule import before_update
from pool_catalog import score_table,COUNTS
from pool_runtime import PoolStarts
from grow_source import PARENTS,before_reset,first_batch,signature,fingerprint,first_score,parent_risk,REFERENCE
from search_trial import Trial
from flow_hook import Feedback
from flat_source import law

# Match the original float64 CPU reduction order for the archived score sums.
torch.set_num_threads(4)
torch.manual_seed(3628)


def rejects(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError(f)


assert tuple(PARENTS)==kinds
cells=torch.repeat_interleave(torch.arange(5),torch.tensor(COUNTS))
if bankroot:
    from pool_runtime import BANK
    from pool_catalog import check
    cells=check(Path(bankroot),BANK)['cells'].long()
else:
    # The shuffled bank order is private. Bind the stand-in to its own known p, q and ratio only in this subprocess.
    import flat_source
    testp,_=score_table(cells,torch.ones(len(cells),dtype=torch.float64))
    testq=torch.full_like(testp,1./len(testp))
    flat_source.TABLE=fingerprint([testp,testq])
    flat_source.RATIO=fingerprint([(testp/testq).float()])
    for trial in PARENTS.values():
        if trial['uniform']:
            trial.update(table=flat_source.TABLE,ratio=flat_source.RATIO)
models=[]
for j in range(2):
    members=kinds[3*j:3*j+3]
    model=torch.nn.Linear(4,3).eval()
    other=torch.nn.Linear(4,3).eval()
    if not root:
        scores=torch.rand(262144,dtype=torch.float64)
        p,q=score_table(cells,scores)
        for name in members:
            r=PARENTS[name]
            r.update(model=signature(model.state_dict()),scores=fingerprint([scores]))
            if not r['uniform']:
                r.update(table=fingerprint([p,q]),ratio=fingerprint([(p/q).float()]))
        current=model.state_dict()
    else:
        state=parent_risk(Path(root),members[0],REFERENCE)
        scores,current=state['scores'],state['model']
        p,q=score_table(cells,scores)
    models.append(signature(current))
    for name in members:
        r=PARENTS[name]
        assert signature(current)==r['model']
        assert r['uniform']==name.endswith('a')
        assert (r['mode']=='tree')==name.endswith('c')
        for n in (40,1000):
            t=Trial(name,152,n)
            assert t.arm==r['mode'] and t.seeds==(152,153)
            assert t.control.name==(members[1] if name==members[2] else name)
            assert t.entropy==0. and t.stem==f'Search{name.capitalize()}S152U{n}'
            a=SimpleNamespace(entropy_coef=0.,pool_update=0)
            for step in range(1,n+1):
                before_update(a,t,step*32)
                assert a.entropy_coef==0. and a.pool_update==step
            rejects(before_update,a,t,(n+1)*32)
        for bad in ((68,1000),(152,7000),(153,1000),(152,36)):
            rejects(Trial,name,*bad)
    for seed in (152,153):
        checks=[]
        for name in members:
            v=PARENTS[name]
            if root:
                assert parent_risk(Path(root),name,REFERENCE)['summary']['current']==signature(current)
            draw=PoolStarts(cells,760000+seed,scores,v['uniform'])
            target=SimpleNamespace(seed=seed,mode=v['mode'],draw=draw,proposal=dict(global_mass=0. if v['uniform'] else .5))
            rejects(before_reset,target,name,other.state_dict())
            if name==members[1]:
                rejects(before_reset,target,members[0],current)
                rejects(before_reset,target,members[2],current)
            before_reset(target,name,current)
            ids=draw.draw(4096)
            u=draw.tape[0][:4096]
            if v['uniform']:
                law(draw.p,draw.q,draw.ratio)
                assert torch.equal(ids,(u*262144).long())
            else:
                assert torch.equal(draw.q,q)
            draw.requests=[torch.stack((torch.arange(4096),ids),1).int()]
            target.first=ids.clone()
            weight=draw.mass(ids,ids)
            one=torch.ones_like(ids)
            first_batch(target,ids,one,weight,one*0)
            rejects(first_batch,target,ids,one,weight.roll(1),one*0)
            rejects(first_batch,target,ids,one,weight,one)
            rejects(first_batch,target,ids.roll(1),one,weight,one*0)
            checks.append((u.clone(),ids.clone(),weight.clone()))
            net=SimpleNamespace(state_dict=lambda:current) if v['mode']=='tree' else None
            fb=SimpleNamespace(index=0,cohorts=[],observed=-1,net=net,rank=seed-152,state=v['model'],draw=draw)
            draw.draw(32)
            if net is not None:
                out=torch.rand(4096,3)
                rejects(Feedback.finish,fb)
                rejects(first_score,fb,net,9,out)
                rejects(first_score,fb,other,8,out)
                first_score(fb,net,8,out)
            Feedback.finish(fb)
        assert all(torch.equal(checks[0][0],v[0]) for v in checks)
        assert not torch.equal(checks[0][1],checks[1][1])
        assert all(torch.equal(v,w) for v,w in zip(checks[1],checks[2],strict=True))
assert models[0]!=models[1]
for old in ('growplain','growtree','matchclose','reclose','finishpd'):
    rejects(Trial,old,152,1000)
"""


def test(bankroot='',mode='fixture'):
    assert mode in ('fixture','sealed')
    root=bankroot if mode=='sealed' else ''
    assert mode=='fixture' or root
    repo=Path(__file__).resolve().parents[1]
    doc=synthetic()
    for field,bad in (('source','growtree'),('age',65000),('at',128000),('model',doc['growtree']['model'])):
        mismatch=deepcopy(doc)
        mismatch['growplain'][field]=bad
        rejects(expand,mismatch)
    with TemporaryDirectory() as tmp:
        program=Path(tmp)/'code'
        if root:
            first=build(repo,program,True)
            assert first==build(repo,program,False)
            doc=json.loads((repo/'official'/'finishParents65.json').read_bytes())
        body=files(repo,doc)
        for k,b in body.items():
            f=program/k
            if root:
                assert f.read_bytes()==b
            else:
                f.parent.mkdir(parents=True,exist_ok=True)
                f.write_bytes(b)
        for k,s in [('flow_hook.py','self.cohorts=[]'),('pool_schedule.py','==64001'),
                    ('grow_source.py','risk-192000.pt'),('commit_guard.py',"name='softtime'")]:
            assert s in (program/k).read_text()
        prefix=f'root={str(root)!r}\nbankroot={str(bankroot)!r}\nkinds={TRIALS!r}\n'
        run=subprocess.run([sys.executable,'-c',prefix+CODE],cwd=program,env=dict(os.environ,PYTHONPATH=str(program)),
                           stdout=subprocess.PIPE,text=True,check=True)
        assert run.stdout.count('GROW_FIRST ')==12 and run.stdout.count('GROW_SCORE ')==4


if __name__=='__main__':
    test(*sys.argv[1:])
    print('two parents, three laws, first-batch weights, first scoring and zero-entropy schedules checked')

"""Offline checks for the parent receipt, reset accounting and untouched native PPO update."""
import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from span_build import files as old
from stride_build import build
from stride_parent import FIRST,LEGACY,SIM,compare,validate,phase

HERE=Path(__file__).resolve().parent


def reject(call,*args):
    try:
        call(*args)
    except (AssertionError,ValueError,KeyError):
        return
    raise AssertionError('unexpected pass')


def fixture(age=69000):
    def h(s):
        return sha256(str(s).encode()).hexdigest()
    cfg=phase(age)
    first=cfg['first']
    n=10000 if age==69000 else 4000
    model=dict(sha=h(1),optimizer_steps=20*(age+1),observations=8388739072+262144*(age-53000))
    d=dict(age=age,stem=cfg['job'],code=FIRST,seeds=[first-2,first-1],parent=LEGACY,sim=SIM,
           lr=3.375000233063474e-5,solver_faults=0,entropy_on=n,entropy_off=0,pilot=h(3),
           windows=[dict(at=x) for x in range(age-n+100,age+1,100)],total=dict(steps=n*262144))
    a=dict(**d,log=h(4),prefix=h(5),repeated_start=[{},{}],
           checkpoints=[dict(age=i,**model) for i in range(age-n+200,age+1,200)])
    b=dict(**d,model=model,log=h(5),config={'params/agent.yaml':h(6),'params/env.yaml':h(7)})
    return a,b,h(8),h(9)


def runtime():
    import torch
    import span_restore as s
    import span_launch
    assert span_launch.OFFICIAL==s.PARENT and s.SEEDS[0]==72+(s.BASE-69000)//2000
    cells=torch.arange(8192)%35
    acc=SimpleNamespace(sampled_slots=torch.arange(4096),sampled_cells=cells[:4096].clone(),state_cell_indices=cells)
    raw=SimpleNamespace(event_manager=SimpleNamespace(get_term_cfg=lambda k:SimpleNamespace(func=acc)))
    runner=SimpleNamespace(env=SimpleNamespace(unwrapped=raw))
    assert s.census(runner)==[820,819,819,819,819]
    acc.sampled_cells[0]=1
    reject(s.census,runner)
    acc.sampled_cells[0]=0
    s.event=lambda *event:records.append(event)
    for n in (36,4000):
        records=[]
        p={'lr':s.START_LR}
        def native():
            p['lr']=alg.learning_rate=1e-5
            return 23
        alg=SimpleNamespace(update=native,optimizer=SimpleNamespace(param_groups=[p]),
                            learning_rate=s.START_LR,entropy_coef=.006)
        done=s.schedule(alg,n,s.SEEDS[0],lambda:s.census(runner))
        reject(done)
        for i in range(n):
            assert alg.update()==23
        done()
        reject(alg.update)
        assert [x[2] for x in records if x[0]=='LONG_ACTIVE']==([36] if n==36 else list(range(100,4001,100)))
        assert len([x for x in records if x[0]=='LONG_STEP' and x[3]==.006])==n
        assert records[-1]==('LONG_DONE',s.SEEDS[0],n)
    reject(s.entropy,10000,1)
    reject(s.entropy,4000,4001)
    assert s.entropy(4000,4000)==.006


def test():
    for age in (68000,69001,70000,True):
        reject(phase,age)
    both=fixture()
    sample=compare(*both)
    for k in ('prefix','entropy_off','stem','seeds','lr','age','code','solver_faults'):
        a,b,c,h=copy.deepcopy(both)
        a[k]=None
        reject(compare,a,b,c,h)
    for k in ('optimizer_steps','observations'):
        sp=copy.deepcopy(sample)
        sp['model'][k]+=1
        reject(validate,sp)
    for field,x in [('lr',0.),('lr',float('nan')),('entropy_on',9999),('parent','0'*64),
                    ('entropy_off',1),('seeds',[72,73]),('stem','AdaptiveLongS72U4000')]:
        reject(validate,dict(sample,**{field:x}))
    base=old(HERE.parent)
    for age in (69000,73000,101000):
        raw=(json.dumps(compare(*fixture(age)),indent=2)+'\n').encode()
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'pin'
            assert build(HERE.parent,dest,raw,True)==build(HERE.parent,dest,raw,False)
            assert {k for k,v in base.items() if (dest/k).read_bytes()!=v}=={'span_restore.py','span_launch.py'}
            src=(dest/'span_launch.py').read_text()
            assert f'=={age+1}' in src and 'BalancedVariantScore' in src and '==59001' not in src
            subprocess.run([sys.executable,'-c',RUNTIME],cwd=dest,check=True,
                           env=dict(os.environ,PYTHONPATH=str(dest)))
            (dest/'stride.json').write_bytes(raw+b' ')
            reject(build,HERE.parent,dest,raw,False)


if __name__=='__main__':
    import inspect
    RUNTIME='from types import SimpleNamespace\n'+inspect.getsource(reject)+inspect.getsource(runtime)+'\nruntime()\n'
    test()
    print('verified remaining 475 sources, full entropy, live census, and three restart boundaries')

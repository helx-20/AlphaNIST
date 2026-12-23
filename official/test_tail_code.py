"""Exercise the isolated launcher guard, optimizer state, and per-rank start checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import sys
import torch

from entropy_code import VERSIONS
from tail_code import build
from tail_source import optimizer
from tail_training import SEEDS,initial,stem


def reject(f):
    try:
        f()
    except (AssertionError,ValueError):
        return
    raise AssertionError('bad restart accepted')


def headers(arm,n):
    model=Path('/example/model_58000.pt')
    ref=dict(lock='f'*64,lr=1e-5,banks=['a'*64,'b'*64])
    entropy=.006 if arm=='bonus' else 0.
    name=stem(arm,n)
    lines=['AUDIT 32 [0, 400, 2, 397, 0] lr 1e-05']
    for j in range(2):
        seed=SEEDS[n]+j
        lines.extend(['CAP 0.0','FIVE_OFFICIAL success',
                      f'SAMPLER {seed} BalancedVariantScore 5 7',
                      f'SEARCH_START {name} {seed} {entropy} {n}',
                      f'LIGHT_START control {seed} 58001 0.995 0.9 {entropy} 0.01',
                      f"EXTEND_START {name} {seed} {66+j} {ref['lock']}",
                      f'PPO_REDUCTION {seed} loss rollout',
                      f"TARGET_START control {seed} {ref['banks'][j]} {str(j)*64} 0.0 0 age_zero",
                      f'CONTINUE {model} next 58001 lr 1e-05 fresh reset statistics'])
    assert initial(lines,model,ref,arm,n)['first']==[0,400,2,397,0]
    for token in ('58001','age_zero','BalancedVariantScore','0.995','loss rollout','CAP 0.0'):
        wrong=[x.replace(token,'other') for x in lines]
        reject(lambda:initial(wrong,model,ref,arm,n))
    reject(lambda:initial(lines+['SOLVER_FAULT 1'],model,ref,arm,n))


def test_opt():
    raw=dict(param_groups=[dict(lr=1e-5,params=list(range(45)))],
             state={i:dict(step=torch.tensor(1160020.),exp_avg=torch.ones(2),exp_avg_sq=torch.ones(2))
                    for i in range(45)})
    model=dict(optimizer_state_dict=raw)
    assert optimizer(model)==1e-5
    raw['state'][22]['step']-=1
    reject(lambda:optimizer(model))
    raw['state'][22]['step']+=1
    raw['state'][22]['exp_avg_sq'][1]=-1
    reject(lambda:optimizer(model))


if __name__=='__main__':
    test_opt()
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)/'branch'
        manifest=build(folder,True)
        assert manifest==build(folder)
        for arm in VERSIONS:
            for n in SEEDS:
                headers(arm,n)
            env=dict(os.environ,PYTHONPATH=str(folder/arm),CUDA_VISIBLE_DEVICES='')
            script="""from search_trial import Trial
from extension_source import PARENT
assert PARENT=='EntropyOrdinaryS68U5000'
for first,n in [(680,1000),(980,36)]:
 t=Trial('ordinary',first,n,5000)
 print(t.stem,t.entropy,t.arm,t.catalogs,t.control==t)
for a,b,c in [(68,5000,5000),(680,1000,1000),(680,36,5000)]:
 try:Trial('ordinary',a,b,c)
 except AssertionError:continue
 raise AssertionError('wrong plan')
"""
            # Use the same Python distribution as the parent process.
            py=Path('pyfast').resolve()
            cmd=[str(py if py.exists() else sys.executable),'-c',script]
            data=subprocess.check_output(cmd,cwd=tmp,env=env).decode().splitlines()
            assert data==[f"{stem(arm,n)} {0. if arm=='zero' else .006} control (66, 67) True" for n in (1000,36)]
        p=folder/'bonus'/'train.py'
        p.write_bytes(p.read_bytes()+b'\n')
        reject(lambda:build(folder))
    print('TAIL_CODE_OK')

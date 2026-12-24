"""Replay short and long synthetic logs including a deliberately shifted active-lane sample."""
import copy
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from test_stride_build import reject,fixture
from stride_parent import compare
from stride_build import build as runtime
from stride_review import TRAIN,build
from stride_counts import census

HERE=Path(__file__).resolve().parent


def counts():
    seeds=(72,73)
    first=[dict(seed=s,first=[820,819,819,819,819]) for s in seeds]
    log=[]
    for i in (100,200):
        log.extend([f'LONG_STEP {s} {i} 0.006 1e-5 1e-5' for s in seeds])
        log.extend([f'LONG_ACTIVE {s} {i} {820-i//100} {819+i//100} 819 819 819' for s in seeds])
    windows=[dict(at=i,by_task=[[0,100,0,0,0] for _ in range(5)]) for i in (69100,69200)]
    def check(ls):
        out=copy.deepcopy(windows)
        ans=census(ls,first,seeds,200,out,69000)
        assert ans['resets']==[196,204,200,200,200]
        assert out[1]['resets']==[98,102,100,100,100]
        assert ans['last']==[1636,1642,1638,1638,1638]
    check(log)
    for bad in (log[1:],log[:-1],log+[log[-1]],log[:2]+log[4:6]+log[2:4]+log[6:],
                [x.replace('818 821','819 821') for x in log]):
        reject(check,bad)
    windows[1]['by_task'][0][1]=1
    reject(check,log)


def generated():
    import json
    from span_restore import RECEIPT as p
    from span_state import trace,steps,TRAIN,PARENT,SIM,START_LR,SEEDS,stem,cut,BASE
    from span_transfer import members
    from span_audit import audit
    name=stem(36)
    path=f'/jobs/{name}/logs/rsl_rl/nist/new_five_4096_0/model_{BASE+36}.pt'
    origin=f"/jobs/{p['stem']}/logs/rsl_rl/nist/old_five_4096_0/model_{BASE}.pt"
    log=[f'HOST_RUN {name} 4 5 {SIM} {TRAIN}']
    count,adam=p['model']['observations'],p['model']['optimizer_steps']
    for j,s in enumerate(SEEDS):
        a=dict(bank=str(j)*64,slots=str(j+2)*64,age=str(j+4)*64,first=[800]*4+[896],catalog=[1600]*4+[1792],
               seed=s,lr=START_LR,model=PARENT,observations=count,adam=adam,completed=0,missing=0,
               rates=[0.,0.],min_age=0,max_age=349,nonzero=4083,distinct=3105)
        log.extend(['CAP 0.0','FIVE_OFFICIAL success_reward weight=25.0',
                    f'CONTINUE {origin} next {BASE+1} lr {START_LR} fresh reset statistics',
                    f'LONG_PARENT {s} {PARENT} {BASE} {adam} {count} {START_LR}',
                    f'SAMPLER {s} BalancedVariantScore 5 7','ADAPTIVE_FIRST '+json.dumps(a)])
    updates=[]
    for i in range(1,4001):
        updates.append(f'AUDIT {32*i} [0, {i}, 0, 0, 0] lr {START_LR}')
        updates.extend(f'LONG_STEP {s} {i} 0.006 {START_LR} {START_LR}' for s in SEEDS)
    log.extend(updates[:108])
    log.extend(f'LONG_ACTIVE {s} 36 820 819 819 819 819' for s in SEEDS)
    log.extend([f'STAGED {path} 1152','TRAIN_END 1152 [0, 36, 0, 0, 0]',f'VERIFIED {path} 1152 1499'])
    raw='\n'.join(log)+'\n'
    r=trace(raw.encode(),BASE+36)
    assert r['occupancy']['first']==[1600]*4+[1792] and r['occupancy']['last']==[1640]+[1638]*4
    assert r['entropy_on']==36 and r['entropy_off']==0
    for a,b in [('CAP 0.0','CAP 0.9'),('BalancedVariantScore','broken'),('LONG_ACTIVE','missing'),
                ('HOST_RUN','SOLVER_FAULT\nHOST_RUN'),(' 36 0.006 ',' 36 0.0 '),(' 820 819 ',' 819 819 '),
                ('old_five_4096_0','bad'),('1499','1550')]:
        assert a in raw
        reject(trace,raw.replace(a,b,1).encode(),BASE+36)
    assert len(steps(updates,4000,4000)[1])==4000
    updates[-1]=updates[-1].replace(' 0.006 ',' 0.0 ')
    reject(steps,updates,4000,4000)
    assert f'model_{BASE+4000}.pt' in members(BASE+4000)


def test():
    counts()
    for age in (69000,73000):
        raw=(json.dumps(compare(*fixture(age)),indent=2)+'\n').encode()
        with TemporaryDirectory() as tmp:
            pin=Path(tmp)/'pin'
            out=Path(tmp)/'audit'
            runtime(HERE.parent,pin,raw,True)
            pin.with_suffix('.commit').write_text(TRAIN+'\n')
            assert build(out,pin,True)==build(out,pin,False)
            code=inspect.getsource(reject)+inspect.getsource(generated)+'\ngenerated()\n'
            subprocess.run([sys.executable,'-c',code],cwd=out,check=True,
                           env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(out),str(pin)))))
            pin.with_suffix('.commit').write_text('0'*40)
            reject(build,out,pin,False)


if __name__=='__main__':
    test()
    print('official active counters, time order, sampled launch, pilot and last entropy passed')

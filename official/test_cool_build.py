"""Verify the exact sources, prior checkpoints and every effective entropy coefficient."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from cool_build import build,KINDS,original

CODE="""
from types import SimpleNamespace
from pool_schedule import before_update
from pool_runtime import PoolTarget
from search_trial import Trial
from grow_source import first_draw

for n in (40,1000):
    tr=Trial(name,seed,n)
    assert tr.entropy==0. and tr.arm=='control'
    assert tr.control==tr
    a=SimpleNamespace(entropy_coef=tr.entropy,pool_update=0)
    for i in range(1,n+1):
        before_update(a,tr,32*i)
        assert a.entropy_coef==0. and i==a.pool_update
for k,s,n in [(name,seed,5000),(name,seed,7000),(name,seed,60),(name,seed+2,1000),('flowplain',66,1000)]:
    try:
        Trial(k,s,n)
    except AssertionError:
        continue
    raise AssertionError('invalid control')
"""


def test():
    repo=Path(__file__).resolve().parents[1]
    for kind,(name,seed,age) in KINDS.items():
        src,h=original(repo,kind)
        with TemporaryDirectory() as tmp:
            d=Path(tmp)/'control'
            data=build(repo,d,kind,True)
            assert data==build(repo,d,kind,False) and data['source']==h
            changed={k for k in src if (d/k).read_bytes()!=src[k]}
            shared={'pool_schedule.py','search_trial.py'}
            if age==58000:
                assert changed==shared|{'flow_hook.py'}
                assert 'self.cohorts=[]' in (d/'flow_hook.py').read_text()
            else:
                assert changed==shared|{'pool_runtime.py','commit_guard.py'}
            prefix=f'name={name!r}\nseed={seed}\n'
            subprocess.run([sys.executable,'-c',prefix+CODE],cwd=d,
                           env=dict(os.environ,PYTHONPATH=str(d)),check=True)


if __name__=='__main__':
    test()
    print('two isolated cooldown builds OK')

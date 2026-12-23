"""The frozen catalog is identical in all trials. Only the two local training seeds change."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
from replica_build import FAMILIES,build,screening


def test():
    repo=Path(__file__).resolve().parents[1]
    for family,methods in FAMILIES.items():
        base=screening(repo,family)
        with TemporaryDirectory() as folder:
            dest=Path(folder)/'fresh'
            assert build(repo,dest,family,True)==build(repo,dest,family,False)
            diff={p for p in base if base[p]!=(dest/p).read_bytes()}
            allowed={'search_trial.py','pool_runtime.py'}
            assert diff==(allowed|{'flow_hook.py'} if family=='refresh' else allowed)
            cmd="""
from search_trial import Trial
from pool_catalog import SEEDS
from pool_runtime import PoolTarget
assert SEEDS==(66,67)
for method in METHODS:
    for seed,n in ((142,5000),(144,5000),(146,5000),(148,5000),(180,36)):
        t=Trial(method,seed,n)
        assert t.seeds==(seed,seed+1) and t.entropy==.006
        assert t.stem==f'Search{method.capitalize()}S{seed}U{n}'
        assert (t.arm=='tree')==method.endswith(('tree','light'))
        assert t.control.seeds==t.seeds
    for seed,n in ((66,5000),(142,36),(180,5000),(143,5000),(150,5000),(144,1000)):
        try:
            Trial(method,seed,n)
        except AssertionError:
            continue
        raise AssertionError('unexpected training assignment')
"""
            subprocess.run([sys.executable,'-c',cmd.replace('METHODS',repr(methods))],
                           cwd=dest,env=dict(os.environ,PYTHONPATH=str(dest)),check=True)
            assert build(repo,dest,family,False)['family']==family


if __name__=='__main__':
    test()
    print('three source manifests and fresh training pairs verified')

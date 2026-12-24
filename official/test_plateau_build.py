"""Exercise the same generator on an earlier verified open parent, without a simulator."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys

from plateau_build import build,files


def reject(fn):
    try:
        fn()
    except (AssertionError,KeyError,ValueError):
        return
    raise AssertionError('invalid parent was accepted')


def run():
    a=Path(__file__).resolve().parent
    code='a'*40
    raw=(a/'reachgrowplain80.json').read_bytes()
    origin=json.loads(raw)
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/'isolated'
        report=build(a.parent,dest,raw,code,True)
        assert build(a.parent,dest,raw,code,False)==report
        assert (dest/'reach.json').read_bytes()==raw
        subprocess.run([sys.executable,'-c',"""
import cool_audit,cool_release,cool_state,flow_hook,pool_runtime
from search_trial import Trial
from pool_schedule import coefficient
from grow_source import AGES,UPDATES,PILOT,PARENTS
from pathlib import Path
assert AGES==(81000,) and PILOT==40 and UPDATES==1000
assert cool_state.TRAIN=='a'*40
assert cool_release.location(Path('.'),'close81').parts[-2:]==('plateau81','close81_five_4096_0')
for n in (40,1000):
    t=Trial('growplain',78,n)
    assert (t.stem,t.name,t.seeds,80000,PARENTS[t.name])==cool_state.spec('close81',n)
    assert t.control==t and t.arm=='control' and t.entropy==0.
    assert all(coefficient(n,i)==0. for i in range(1,n+1))
for fn in (lambda:Trial('growplain',78,4000),lambda:Trial('growtree',78,1000),
           lambda:Trial('growplain',80,1000),lambda:cool_state.spec('close85',40),
           lambda:coefficient(40,41)):
    try:
        fn()
    except (AssertionError,KeyError):
        continue
    raise AssertionError()
"""],cwd=dest,check=True)
        for field,bad in [('source','growtree'),('age',84000),('code','a'*40),('entropy_off',1000),
                          ('at',64000),('seeds',[78,79]),('ratio','x')]:
            reject(lambda:files(a.parent,json.dumps(dict(origin,**{field:bad})).encode(),code))
        with (dest/'pool_schedule.py').open('ab') as out:
            out.write(b'\n')
        reject(lambda:build(a.parent,dest,raw,code,False))
    print('plateau source, isolated import, zero schedule, seed, parent and mutation checks passed')


if __name__=='__main__':
    run()

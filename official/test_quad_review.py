"""Reject missing ranks, double-counted observations, bad rates and shifted adaptations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import numpy as np
from quad_review import build
from quad_check import inspect,policy_rate


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('accepted corrupt audit')


def main():
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/'quad'
        pin=Path('quad76v2').resolve()
        assert build(dest,pin,True)==build(dest,pin,False)
        subprocess.run([sys.executable,'-B','-c',"""
import sys
sys.path.insert(1,sys.argv[1])
import more_state,more_audit,more_transfer,global_replay,flow_proof
from more_state import ident,refits,SEEDS
from light_report import STEPS
assert STEPS==524288 and SEEDS==(74,75,76,77)
assert ident('growplain',72036)==('QuadGrowplainS74U36',36,'control')
a='a'*64
test=[f'FLOW_START {j} {a} 512 1152' for j in range(4)]
for t,z in [(512,'b'),(1152,'c')]:
    test.extend([f'FLOW_READY {j} {t} {z*64} {a} {5000+t+j} 0.1' for j in range(4)])
test.extend([f'FLOW_END {j} {"c"*64} {5512+j} {6152+j}' for j in range(4)])
assert refits(test,{'model':a},36,36,False)[1]['offsets']==[6152,6153,6154,6155]
try:
    refits(test[:-1],{'model':a},36,36,False)
except AssertionError: pass
else: raise AssertionError('missing fourth worker')
""",str(pin)],cwd=dest,check=True)
    initial=float(np.float32(.0001))
    for boundary in (0.,.005,.02):
        assert policy_rate(initial,float(np.float32(boundary)))==initial
    assert policy_rate(initial,float(np.float32(.001)))>initial
    assert policy_rate(initial,float(np.float32(.03)))<initial
    logs=[f'FOUR_REDUCTION {r} {k} {j} [(0.1, 1e-7), (0.3, 2e-7)]'
          for k in range(1,21) for j in (0,1) for r in range(4)]
    adapt='FOUR_ADAPT 1 13369999360 '+str([(float(np.float32(.01)),initial)]*20)
    def check(lines):
        return inspect(lines,1,initial,[[initial]]*4)
    assert check(logs+[adapt])['inner']==20
    reject(lambda:check(logs[1:]+[adapt]))
    reject(lambda:check(logs+[adapt.replace('13369999360','13369737216')]))
    reject(lambda:check(logs+[adapt.replace(str(initial),'0.1',1)]))
    reject(lambda:check([logs[0].replace('1e-7','0.1')]+logs[1:]+[adapt]))
    print('four ranks, KL bounds, counts, offsets, reduction and drift checks passed')


if __name__=='__main__':
    main()

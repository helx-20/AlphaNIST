"""Check parent binding, release isolation and unused final tables of both schedules."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import rapid_build
import rapid_review
import reach_build
import reach_review
from test_reach_parent import fake


def test():
    repo=Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        for fast in (False,True):
            folder='rapid' if fast else 'reach'
            make=rapid_build if fast else reach_build
            review=rapid_review if fast else reach_review
            pin=Path(tmp)/(folder+'Base')
            audit=Path(tmp)/(folder+'Audit')
            row=dict(fake('growplain',72),code=reach_review.TRAIN)
            make.build(repo,pin,json.dumps(row).encode(),True)
            assert review.build(audit,pin,True)==review.build(audit,pin,False)
            env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(audit),str(pin),str(repo/'official')]))
            subprocess.run([sys.executable,str(audit/'test_more_state.py')],cwd=tmp,env=env,check=True)
            cmd=f"""
from more_state import ident,TRAIN,PILOT
from more_transfer import location
from more_audit import Trial
from flow_proof import changes
from flow_paths import schedule
from pathlib import Path
from test_terminal_table import check
assert TRAIN=={(rapid_review.TRAIN if fast else reach_review.OPEN_TRAIN)!r}
for n in (PILOT,4000):
    check(changes,[c.at for c in schedule(n)])
    t=Trial('growplain',74,n)
    assert ident('growplain',72000+n)[0]==t.stem
for a in range(73000,77000,1000):
    assert location(Path('root'),'growplain',a).parts[-3]=='{folder}76'
"""
            subprocess.run([sys.executable,'-c',cmd],cwd=tmp,env=env,check=True)
    print('Both open-entropy schedules leave the final table unused')


if __name__=='__main__':
    test()

"""Verify job naming, isolation of H's pilot, and probability repair against both original seals."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys

from focus_resume import make as original
from focus_recheck import continue_review
from focus_review import files
from retry_resume import make, PREV, REPO, PLAN, NAME, seal, decision
from retry_recheck import amend
from redo_build import make as repaired


def test():
    inp=REPO/'official'
    sel=decision(inp)
    raw=(inp/'riskmeanParent76.json').read_bytes()
    parent=json.loads(raw)
    prev=original(REPO,raw,sel,parent['code'])[0]
    data,r=make(REPO,raw,sel,parent['code'])
    assert data['flow_hook.py']==repaired(REPO,sel,'meanredo')[0]['flow_hook.py']
    assert data['renew_plan.py']==prev['renew_plan.py'] and b"TAG='riskmean'" in prev['renew_plan.py']
    assert data['search_trial.py'].replace(b'Riskretry',b'{TAG.capitalize()}')==prev['search_trial.py']
    assert set(data)==set(prev)|{'redo_guard.py'}
    for name in prev:
        if name not in ('flow_hook.py','search_trial.py'):
            assert prev[name]==data[name]
    try:
        make(REPO,raw+b' ',sel,parent['code'])
    except AssertionError:
        pass
    else:
        raise AssertionError('unbound parent')
    first=files(Path(PREV))
    a=continue_review(first,'c'*40,parent,json.loads(data['score_origin.json']),r)
    out=amend(a,r)
    assert {k for k,v in out.items() if v!=a[k]}=={'more_audit.py','more_state.py','renew_check.py','more_transfer.py'}
    assert b"Path('RenewRiskretryS76U36.json')" in out['renew_check.py']
    assert b"TAG=='riskmean'" in out['more_state.py']
    assert b"renew80riskretry" in out['more_transfer.py']
    with TemporaryDirectory() as tmp:
        pin=Path(tmp)/NAME
        d=Path(tmp)/('audit'+NAME+'r1')
        d.mkdir()
        for k,v in out.items():
            (d/k).write_bytes(v)
        assert seal(REPO,pin,True)==seal(REPO,pin,False)==r
        subprocess.run([sys.executable,'-I','-c',"""import sys
from pathlib import Path
sys.path[:0]=sys.argv[1:]
from renew_plan import TAG
from search_trial import Trial
import more_audit,more_state
assert TAG=='riskmean'
for n in (36,4000):
    t=Trial('growtree',76,n)
    assert t.arm=='tree' and t.seeds==(76,77) and t.entropy==.006
    assert t.stem=='RenewRiskretryS76U'+str(n)
    assert more_state.ident('growtree',76000+n)[0]==t.stem
    assert t.folder(Path('.')).name==t.stem
""",str(d),str(pin)],check=True)
    assert r['repair']==PLAN
    print('H rerun: matched original lineage, 36/4000, separate logs, pilot and export, same policy tag')


if __name__=='__main__':
    test()

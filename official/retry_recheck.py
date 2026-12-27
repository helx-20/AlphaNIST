"""Independently verify the second H attempt, including its own pilot and flow code."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

from focus_recheck import continue_review
from focus_review import REPO, files as initial
from retry_resume import NAME, PREV, GUARD, PLAN, PARENT, seal
from sprint_build import edit


def tail_revision(repo,pin):
    assert pin.name==NAME
    rev=pin.with_suffix('.commit').read_text().strip()
    assert re.fullmatch('[0-9a-f]{40}',rev)
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])
    assert git('log','--format=%H','--diff-filter=A','--','official/retry_resume.py').decode().splitlines()==[rev]
    for key in ['retry_resume.py','retry_recheck.py','redo_guard.py','FOCUS_RETRY_CN.md',
                'focus_resume.py','focus_recheck.py','riskmeanParent76.json']:
        assert git('show',rev+':official/'+key)==(repo/'official'/key).read_bytes()
    assert sha256((pin/'reach.json').read_bytes()).hexdigest()==PARENT
    return rev


def amend(body,r):
    assert r['tag']=='riskmean' and r['physical']=='riskretry' and r['repair']==PLAN
    assert r['sha']['redo_guard.py']==GUARD
    data=body.copy()
    edit(data,'more_state.py',("f'Renew{TAG.capitalize()}S76U{n}'","f'RenewRiskretryS76U{n}'"))
    edit(data,'more_transfer.py',("'renew80riskmean'","'renew80riskretry'"))
    edit(data,'renew_check.py',("Path('Renew'+TAG.capitalize()+'S76U36.json')","Path('RenewRiskretryS76U36.json')"))
    edit(data,'more_audit.py',
         ('    modules=(grow_source,search_trial,flow_fit,flow_hook,flow_paths,pool_runtime)',
          f"""    import redo_guard
    modules=(grow_source,search_trial,flow_fit,flow_hook,flow_paths,pool_runtime,redo_guard)
    assert digest(folder/'redo_guard.py')=='{GUARD}'
    assert digest(folder/'flow_hook.py')=='{r['sha']['flow_hook.py']}'
    assert Trial('growtree',76,PILOT).stem=='RenewRiskretryS76U36'
    assert Trial('growtree',76,UPDATES).stem=='RenewRiskretryS76U4000'"""))
    for k,v in data.items():
        ast.parse(v,filename=k)
    return data


def files(pin):
    r=seal(REPO,pin,False)
    rev=tail_revision(REPO,pin)
    parent=json.loads((pin/'reach.json').read_bytes())
    orig=json.loads((pin/'score_origin.json').read_bytes())
    return amend(continue_review(initial(Path(PREV)),rev,parent,orig,r),r)


def build(dest,pin,create):
    assert dest.name=='audit'+NAME+'r1'
    body=files(pin)
    if create:
        dest.mkdir()
        for name,data in body.items():
            with (dest/name).open('xb') as f:
                f.write(data)
    assert {p.name:p.read_bytes() for p in dest.iterdir() if p.is_file()}==body
    assert not any(p.is_dir() and p.name!='__pycache__' for p in dest.iterdir())
    return {k:sha256(b).hexdigest() for k,b in body.items()}


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[-1] in ('check','create')
    print(json.dumps(build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='create'),indent=2))

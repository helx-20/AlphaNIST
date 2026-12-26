"""Independent review of the four policies, including every fork's source ranking."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from action_build import REPO,seal,PLAN,SIGNAL,COUPLE
from sprint_gate import decision
from opposed_review import base,overlay
from sprint_build import edit


def revision(repo,pin):
    rev=pin.with_suffix('.commit').read_text().strip()
    assert len(rev)==40 and all(c in 'abcdef0123456789' for c in rev)
    for k in ['action_build.py','action_signal.py','action_couple.py','ACTION_TRAIN_CN.md']:
        data=subprocess.check_output(['git','-C',str(repo),'show',rev+':official/'+k])
        assert data==(repo/'official'/k).read_bytes(),k
    assert json.loads(pin.with_suffix('.json').read_bytes())==seal(repo,pin,False)
    return rev


def files(pin):
    rev=revision(REPO,pin)
    r=json.loads(pin.with_suffix('.json').read_bytes())
    assert (r['plan'],r['signal'],r['paired'])==(PLAN,SIGNAL,COUPLE)
    assert r['ranking']=='1+p*(1-p)'
    tag=r['tag']
    cfg=decision(REPO/'official')
    data=overlay(base(REPO),cfg,rev)
    edit(data,'more_state.py',("TAG=='opposed'",f"TAG=='{tag}'"))
    edit(data,'more_transfer.py',("'renew76opposed'",f"'renew76{tag}'"))
    edit(data,'more_audit.py',('from opposed_check import verify','from action_check import verify'),
         ("data['pairing']=pairing","data['pairing']=pairing\n    data['ranking']='1+p*(1-p)'"))
    del data['opposed_check.py']
    data['action_check.py']=(REPO/'official'/'action_check.py').read_bytes()
    edit(data,'renew_check.py',
         ("merit(v['pred'].numpy(),v['weight'].numpy())","1.+p.double()*(1.-p.double())"),
         ('exp=merit(self.choices[:,1:3],self.weight).numpy()',
          'p=self.choices[:,0].astype(np.float64)\n        exp=1.+p*(1.-p)'))
    for k,x in data.items():
        ast.parse(x,filename=k)
    return data


def build(dest,pin,create):
    body=files(pin)
    if create:
        dest.mkdir()
        for name,b in body.items():
            with (dest/name).open('xb') as f:
                f.write(b)
    assert {p.name:p.read_bytes() for p in dest.iterdir() if p.is_file()}==body
    assert not any(p.is_dir() and p.name!='__pycache__' for p in dest.iterdir())
    return {k:sha256(v).hexdigest() for k,v in body.items()}


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[-1] in ('create','check')
    print(json.dumps(build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='create'),indent=2))

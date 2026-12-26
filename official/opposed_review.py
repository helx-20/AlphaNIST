"""Derive the independent replay from the archived net-score verifier and the sole gate receipt."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from renew_build import build as build_prior
from renew_review import PRICE_TRAIN, files as previous
from opposed_build import seal,NOISE,GUARD
from sprint_review import overlay as bootstrap
from sprint_gate import choice, decision, OLD

REPO=Path(__file__).resolve().parents[1]
GATE='official/sprintGate76.json'
LOCK='official/opposedSeal76.json'


def revision(repo,pin):
    """The training commit is the single addition of the pairing lock."""
    rev=pin.with_suffix('.commit').read_text().strip()
    assert re.fullmatch('[0-9a-f]{40}',rev)
    def output(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])
    assert output('log','--format=%H','--diff-filter=A','--',LOCK).decode().splitlines()==[rev]
    z=output('show',rev+':'+LOCK)
    assert z==(repo/LOCK).read_bytes()
    d=json.loads(z)
    assert d['control']==GUARD and d['paired']==NOISE and d['sha']==json.loads(pin.with_suffix('.json').read_bytes())['sha']
    assert output('show',rev+':'+GATE)==(repo/GATE).read_bytes()==(pin/'sprint.json').read_bytes()
    return rev


def base(repo):
    with TemporaryDirectory() as d:
        p=Path(d)/'prior'
        build_prior(repo,p,'price','price',20,True)
        return previous(p,'price')


def overlay(body,cfg,rev):
    data=bootstrap(body,cfg,rev)
    def edit(k,a,b):
        t=data[k].decode()
        assert t.count(a)==1,(k,a,t.count(a))
        data[k]=t.replace(a,b).encode()
    edit('more_state.py',"TAG=='sprint'","TAG=='opposed'")
    edit('more_transfer.py',"'renew76sprint'","'renew76opposed'")
    edit('more_audit.py','    ranks=[]','    from opposed_check import verify as verify_pairing\n    pairing=[]\n    ranks=[]')
    edit('more_audit.py','        del record',"""        pairing.append(verify_pairing(folder,record,lines,data['actions'][j]))
        del record""")
    edit('more_audit.py',"    data['restart']=align(data)","""    for r,q in zip(ranks,pairing,strict=True):
        assert r['branches']['copies']==q['count'] and r['seed']==q['seed']
    data['pairing']=pairing
    data['restart']=align(data)""")
    assert 'opposed_check.py' not in data
    data['opposed_check.py']=(REPO/'official/opposed_check.py').read_bytes()
    for k,v in data.items():
        ast.parse(v.decode(),filename=k)
    return data


def files(pin):
    r=seal(REPO,pin,False)
    cfg=decision(REPO/'official')
    assert r['tag']=='opposed' and r['rule']=='price'
    assert all(r[k]==cfg[k] for k in ('limit','scorer','age'))
    rev=revision(REPO,pin)
    return overlay(base(REPO),cfg,rev)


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

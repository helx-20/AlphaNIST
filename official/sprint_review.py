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
from sprint_build import seal
from sprint_gate import choice, decision, OLD

REPO=Path(__file__).resolve().parents[1]
GATE='official/sprintGate76.json'


def revision(repo,pin):
    """The training commit is the single addition of the registered receipt."""
    rev=pin.with_suffix('.commit').read_text().strip()
    assert re.fullmatch('[0-9a-f]{40}',rev)
    def output(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])
    assert output('log','--format=%H','--diff-filter=A','--',GATE).decode().splitlines()==[rev]
    assert output('show',rev+':'+GATE)==(repo/GATE).read_bytes()==(pin/'sprint.json').read_bytes()
    return rev


def base(repo):
    with TemporaryDirectory() as d:
        p=Path(d)/'prior'
        build_prior(repo,p,'price','price',20,True)
        return previous(p,'price')


def overlay(body,cfg,rev):
    expected=choice(cfg['source'],cfg['frozen'])
    assert expected['train'] and all(cfg[k]==v for k,v in expected.items())
    assert re.fullmatch('[0-9a-f]{40}',rev) and rev!=PRICE_TRAIN
    data={k:b.decode() for k,b in body.items()}
    def change(k,a,b):
        assert data[k].count(a)==1,(k,a,data[k].count(a))
        data[k]=data[k].replace(a,b)
    change('more_state.py',PRICE_TRAIN,rev)
    change('more_state.py','assert RULE==TAG and LIMIT==20',
           f"assert RULE=='price' and TAG=='sprint' and LIMIT=={cfg['limit']} and FIT=='{cfg['scorer']}'")
    change('more_transfer.py',"'renew76price'","'renew76sprint'")
    if cfg['age']==8:
        change('renew_check.py','age>=32','age>=8')
    if cfg['scorer']!=OLD:
        change('renew_check.py','from fork_head import load_frozen','from renew_rank import load_frozen')
    for k,v in data.items():
        ast.parse(v,filename=k)
    assert {k for k,v in data.items() if v.encode()!=body[k]} <= {
        'more_state.py','more_transfer.py','renew_check.py'}
    return {k:v.encode() for k,v in data.items()}


def files(pin):
    r=seal(REPO,pin,False)
    cfg=decision(REPO/'official')
    assert r['tag']=='sprint' and r['rule']=='price'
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

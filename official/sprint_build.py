"""Deterministically modify the frozen price run. There is no command-line tuning option."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from renew_build import make as previous,encode
from reach_build import manifest
from sprint_gate import choice,decision,OLD,MODEL

BASE='b6dacdd922e0ff3f4f40f0f59a3a8795ad1a10ce2e6e9c679a6f2920a56f4df4'
EXTENSION='99cfe3d3cc0e70817197ad17b9ed87e6d9bcfb8c94a3d1cbcc65ff026013b777'


def edit(data,key,*changes):
    s=data[key].decode()
    for a,b in changes:
        assert s.count(a)==1,(key,a,s.count(a))
        s=s.replace(a,b)
    data[key]=s.encode()


def overlay(data,folder,selected):
    cfg=choice(selected['source'],selected['frozen'])
    assert cfg['train'] and all(selected[k]==v for k,v in cfg.items())
    result=data.copy()
    receipt=encode(selected)
    assert 'sprint.json' not in result
    result['sprint.json']=receipt
    edit(result,'renew_plan.py',("TAG='price'","TAG='sprint'"),('LIMIT=20',f"LIMIT={cfg['limit']}"))
    if cfg['age']==8:
        edit(result,'renew_split.py',('age>=32','age>=8'),('age[s]>=32','age[s]>=8'))
    if cfg['scorer']==MODEL:
        code=(folder/'refit_head.py').read_bytes()
        assert sha256(code).hexdigest()==EXTENSION and 'refit_head.py' not in result
        result['refit_head.py']=code
        edit(result,'renew_rank.py',
            ('import merit,load_frozen,representation',
             'import merit,load_frozen as anchor,representation\nfrom refit_head import extend,load_refit'),
            (f"FIT='{OLD}'",f"""FIT='{MODEL}'


def load_frozen(path,expected,device):
    assert expected==FIT
    base=anchor(path,'{OLD}',device)
    refit=load_refit(Path(path).with_name('refitHead76.pt'),FIT,base,device)
    return dict(base,params=refit['params'])

"""),
            ("pred=predict_xy(params['params'],f)","pred=predict_xy(params['params'],extend(f,age))"))
    changed={k for k in result if data.get(k)!=result[k]}
    allowed={'renew_plan.py','sprint.json'}
    if cfg['age']==8:
        allowed.add('renew_split.py')
    if cfg['scorer']==MODEL:
        allowed.update(['renew_rank.py','refit_head.py'])
    assert changed==allowed
    for k in changed:
        if k.endswith('.py'):
            ast.parse(result[k].decode(),filename=k)
    return result


def make(repo,selected):
    data,proof=previous(repo,'price','price',20)
    assert sha256(encode(proof)).hexdigest()==BASE
    result=overlay(data,repo/'official',selected)
    return result,dict(proof,base=BASE,tag='sprint',age=selected['age'],limit=selected['limit'],
                       scorer=selected['scorer'],sha=manifest(result))


def seal(repo,dest,create):
    folder=repo/'official'
    selected=decision(folder)
    assert selected['train'],'The validated setting already has a training trajectory'
    assert (folder/'sprintGate76.json').read_bytes()==encode(selected)
    data,report=make(repo,selected)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,b in data.items():
            with (dest/k).open('xb') as f:
                f.write(b)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return report


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[-1] in ('create','check')
    print(json.dumps(seal(Path(__file__).resolve().parents[1],Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))

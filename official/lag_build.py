"""Restore the same 58k policy, changing only the initial-state scoring version to 56k."""
import ast
import json
from pathlib import Path
import sys
from match_build import COOLED,original,BASE,manifest,replace

NAME='lagclose'
ACTOR='c5a07719febfd5c11ef1732a0483e9a008205a7678bba0efdccfa5e6abc24670'
PRIOR={
    "risk": "8a37e2a6e68f3118bd7c9593a2bcdd2caea9070b2a2e5c09e21f0ec9d994dc6b",
    "model": "dbcf0c0ce2fe230fc87c4f8c983bd64cd094b7c8307576a84186421efeee6bf4",
    "scores": "9e6b7f28f541b1f996777ba0f1059c78647e3cf29245c1b6976edcfce2176f93",
    "table": "3bb9d07decbae41729070744a2b6f03e4a7450b3f4e3dc61fd7efe1c46b019e4",
    "ratio": "7933580d20d79ae23691dd1d4cee8735b5cf7a58f8f566764d5a04f64893f33f"
}
LATER='1beb4cefb64ba216d8545936a44edfadb146d8fd201f2a5f741ae27dbe703819'


def files(repo,name):
    assert name==NAME
    data=original(repo)
    for k,v in tuple(data.items()):
        if b'growplain' in v:
            assert k in {'commit_guard.py','five.py','search_trial.py','pool_runtime.py','flow_hook.py','grow_source.py'}
            data[k]=v.replace(b'growplain',NAME.encode())
    src=data['grow_source.py'].decode()
    start=src.index('PARENTS=')+len('PARENTS=')
    end=src.index('\nREFERENCE=',start)
    parents=ast.literal_eval(src[start:end])
    entry=parents[name]
    assert entry['actor']==ACTOR and entry['table']==LATER
    assert all(entry[k]!=v for k,v in PRIOR.items())
    entry.update(PRIOR)
    src=src[:start]+json.dumps(parents,indent=4)+src[end:]
    src=replace(src,'second risk refresh','first risk refresh')
    src=replace(src,'def parent_risk(root,name,stamp):',"def parent_risk(root,name,stamp):\n    assert name=='lagclose'")
    src=replace(src,'risk-128000.pt','risk-64000.pt')
    src=replace(src,"meta['at']==128000","meta['at']==64000")
    src=replace(src,'two last probability vectors','two first-refit probability vectors')
    assert src.count("d['versions'][-1]")==2
    src=src.replace("d['versions'][-1]","d['versions'][1]")
    assert "d['after']==[64000,128000]" in src
    data['grow_source.py']=src.encode()
    for k,z in data.items():
        if k.endswith('.py'):
            ast.parse(z)
        assert b'growplain' not in z
    return data


def build(repo,dest,name,create):
    data=files(repo,name)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,body in data.items():
            with (dest/k).open('xb') as handle:
                handle.write(body)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(base=BASE,source=COOLED,kind=name,entropy=0.,sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
    print(json.dumps(build(Path(__file__).resolve().parents[1],Path(sys.argv[1]),sys.argv[2],
                           sys.argv[3]=='create'),indent=2))

"""Recreate the exact fresh-pair runtime and vary only the scheduled mixture and identifiers."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from replica_build import BASE,PINS,files as previous,manifest
from rolling_build import replace
from share_spec import family,legal_seeds,validated,PLAN,PILOT,SHARES

SOURCES={
    'refresh':'c2e0609579ce486021210e3dc5cbdea886dcbede763aaa7ca5e1d643055cda09',
    'history':'a892c8487d8e72037afdf507c08fe8831ef7cfaf4d1b696898c7d76b2d78f609'}
NAMES={'commit_guard.py':1,'five.py':1,'search_trial.py':8,'pool_runtime.py':1,'flow_hook.py':1}


def files(repo,name):
    validated(Path(__file__).resolve().parent)
    kind=family(name)
    items=previous(repo,kind)
    original=dict(base=BASE,screening=PINS[kind],family=kind,sha=manifest(items))
    assert sha256((json.dumps(original,indent=2)+'\n').encode()).hexdigest()==SOURCES[kind]
    def change(file,*patches):
        s=items[file].decode()
        for old,new in patches:
            s=replace(s,old,new)
        ast.parse(s)
        items[file]=s.encode()
    if name in SHARES:
        events=SHARES[name]
        found={k:v.count(b'flowplain') for k,v in items.items() if b'flowplain' in v}
        assert found==NAMES
        for key in found:
            items[key]=items[key].replace(b'flowplain',name.encode())
            ast.parse(items[key])
        change('pool_catalog.py',
               ('def score_table(cells,risk):',f'MIXTURE={events!r}\n\n\ndef score_table(cells,risk,version=0):'),
               ('    q=.5/len(t)+.5*risk/risk.sum()',
                '    assert type(version) is int and 0<=version<len(MIXTURE)\n'
                '    alpha=MIXTURE[version]\n'
                '    q=(1-alpha)/len(t)+alpha*risk/risk.sum()'))
        change('flow_draw.py',
               ('p,q=score_table(self.cells,risk)','p,q=score_table(self.cells,risk,len(self.at)+1)'))
        change('pool_runtime.py',
               ('        self.proposal=dict(reference=stamp,model=SAFETY,global_mass=.5)',
                '        from pool_catalog import MIXTURE\n'
                '        self.proposal=dict(reference=stamp,model=SAFETY,global_mass=MIXTURE[0],shares=MIXTURE)\n'
                "        event('SHARE_SCHEDULE',self.seed,*MIXTURE)"))
    change('search_trial.py',
           ('        assert self.name in METHODS',f'        assert self.name in METHODS and self.name=={name!r}'),
           ('(self.first,self.updates)==(180,36)',f'(self.first,self.updates)==({PILOT},36)'),
           ('self.first in (142, 144, 146, 148)',f'self.first in {legal_seeds(name)!r}'))
    changed={k for k,v in items.items() if sha256(v).hexdigest()!=original['sha'][k]}
    expected=set(NAMES)|{'pool_catalog.py','flow_draw.py'} if name in SHARES else {'search_trial.py'}
    assert changed==expected
    return items


def build(repo,dest,name,create):
    data=files(repo,name)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for p,b in data.items():
            with (dest/p).open('xb') as f:
                f.write(b)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(base=BASE,previous=SOURCES[family(name)],method=name,shares=SHARES.get(name),
                plan=PLAN,sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),sys.argv[2],sys.argv[3]=='create'),indent=2))

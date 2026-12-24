"""Build the 1,000-update cadence from the exact 2,000-update restart snapshot."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from more_build import files as parent,BASE,manifest

SOURCE='08ea86ae88285ab0d4d4f2777b3d041f7623e34a537bc49fd5d02dc01240edaf'
PILOT=72
POINTS=(32000,64000,96000,128000)
TEST_POINTS=(512,1024,1536,2048)


def edited(body,*edits):
    src=body.decode()
    for a,b,*count in edits:
        assert src.count(a)==(count[0] if count else 1),(a,src.count(a))
        src=src.replace(a,b)
    ast.parse(src)
    return src.encode()


def files(repo):
    content=(repo/'official'/'finishParents65.json').read_bytes()
    data,origin=parent(repo,content)
    info=dict(base=BASE,source=origin,anchors=sha256(content).hexdigest(),sha=manifest(data))
    assert sha256((json.dumps(info,indent=2)+'\n').encode()).hexdigest()==SOURCE
    def change(name,*edits):
        key=name+'.py'
        data[key]=edited(data[key],*edits)
    change('search_trial',('self.name in PARENTS',"self.name=='growplain' and self.name in PARENTS"),
           ('(36,5000)','(72,5000)'),
           ('{family}{self.name.capitalize()}S','{family}FrequentplainS'))
    change('more_plan',('PILOT=36','PILOT=72'),('both risk updates','four risk updates'))
    change('pool_schedule',('OPEN={36:24,5000:4000}','OPEN={72:64,5000:4000}'),
           ('trial.updates==36','trial.updates==72'))
    change('flow_hook',('self.index==2','self.index==len(self.cohorts)==4'),
           ('self.observed==(2 if','self.observed==(4 if'))
    change('flow_paths',('if n==36:','if n==72:'),
           ('(512,1024)',repr(TEST_POINTS)),('(64000,128000)',repr(POINTS)))
    return data,info


def build(repo,dest,create):
    data,prior=files(repo)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for name,body in data.items():
            with (dest/name).open('xb') as f:
                f.write(body)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    hashes=manifest(data)
    assert {k for k,v in prior['sha'].items() if v!=hashes[k]}=={
        'flow_paths.py','flow_hook.py','more_plan.py','pool_schedule.py','search_trial.py'}
    return dict(base=BASE,source=SOURCE,anchors=prior['anchors'],sha=hashes)


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))

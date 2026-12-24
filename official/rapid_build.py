"""From the same 72k checkpoint as the continuous run, refit at four equally spaced times."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from frequent_build import edited
from reach_build import BASE,files as steady,manifest
from reach_parent import validate

PILOT=72
TEST=(512,1024,1536,2304)
FULL=(32000,64000,96000,128000)
PREVIOUS='d441cd8fc5fcfb61c705fb12057867c59b65354e'
ALLOWED={'more_plan.py','search_trial.py','pool_schedule.py','flow_hook.py','flow_paths.py'}


def files(repo,content):
    r=json.loads(content)
    validate(r)
    assert r['age']==72000 and r['source']=='growplain' and r['code']==PREVIOUS
    data,stamp=steady(repo,content)
    baseline=manifest(data)
    def edit(name,*pairs):
        data[name]=edited(data[name],*pairs)
    edit('more_plan.py',('REFERENCE,PILOT,OPEN_UPDATES as UPDATES','REFERENCE,OPEN_UPDATES as UPDATES\nPILOT=72'))
    edit('search_trial.py',('self.updates in (36,4000)','self.updates in (72,4000)'),
         ('{family}{self.name.capitalize()}S','{family}RapidplainS'))
    edit('pool_schedule.py',('OPEN={36:36,4000:4000}','OPEN={72:72,4000:4000}'),
         ('trial.updates==36','trial.updates==72'))
    edit('flow_hook.py',('self.index==2','self.index==len(self.cohorts)==4'),
         ('self.observed==(1 if','self.observed==(3 if'))
    edit('flow_paths.py',('if n==36:','if n==72:'),
         ('(512,1152)',repr(TEST)),('(64000,128000)',repr(FULL)))
    after=manifest(data)
    assert set(after)==set(baseline) and {f for f in after if after[f]!=baseline[f]}==ALLOWED
    return data,dict(base=BASE,source=stamp,anchors=sha256(content).hexdigest(),sha=after)


def build(repo,dest,content,create):
    data,info=files(repo,content)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,body in data.items():
            with (dest/k).open('xb') as out:
                out.write(body)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return info


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),Path(sys.argv[2]).read_bytes(),sys.argv[3]=='create'),indent=2))

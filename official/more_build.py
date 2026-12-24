"""Rebuild the exact 58k extension first. Fork from each 64k state under a different run ID."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from cool_build import original,BASE,manifest
from finish_lock import expand


def files(repo,anchors):
    expand(json.loads(anchors))
    data,source=original(repo,'reclose')
    def change(name,*edits):
        key=name+'.py'
        src=data[key].decode()
        for a,b,*count in edits:
            assert src.count(a)==(count[0] if count else 1),(name,a,src.count(a))
            src=src.replace(a,b)
        ast.parse(src)
        data[key]=src.encode()
    src=data['grow_source.py'].decode()
    old=src[src.index('PARENTS='):src.index('def parent_risk(')]
    change('grow_source',
           (old,'from more_plan import PARENTS,REFERENCE,PILOT,UPDATES,AGES\n\n\n'),
           ('second risk refresh','fifth risk refresh'),
           ("'risk-128000.pt'","'risk-192000.pt'"),("meta['at']==128000","meta['at']==192000"),
           ('model_58000.pt','model_64000.pt'),("state['iter']==58000","state['iter']==64000"),
           ('9699459072','11272323072'),('1160020','1280020'),('(66,67)','(68,69)'),
           ("d['after']==[64000,128000]","d['after']==[64000,128000,192000]"))
    change('search_trial',('58,000','64,000'),('==58001','==64001'),
           ('self.first==68 and self.updates in (60,7000)','self.first==70 and self.updates in (36,5000)'))
    change('pool_runtime',('58k state','64k state'))
    change('pool_schedule',('58k state','64k state'),('==58001','==64001'),('==58000','==64000'),
           ('9699459072','11272323072',2),('1160020','1280020',2),
           ('OPEN={60:48,7000:6000}','OPEN={36:24,5000:4000}'),('trial.updates==60','trial.updates==36'))
    change('flow_hook',('self.index==3','self.index==2'),('self.observed==(3 if','self.observed==(2 if'))
    change('flow_paths',('if n==60:','if n==36:'),('assert n==7000','assert n==5000'),
           ('(512,1024,1536)','(512,1024)'),('(64000,128000,192000)','(64000,128000)'))
    # Each shuffle uses elapsed steps since the 54k checkpoint, never a previous fit's seed.
    change('flow_fit',('SEED+128000+cohort.at','SEED+320000+cohort.at',2))
    for name in ('finish_lock.py','more_plan.py'):
        assert name not in data
        data[name]=(repo/'official'/name).read_bytes()
    data['finishParents65.json']=anchors
    return data,source


def build(repo,dest,create):
    content=(repo/'official'/'finishParents65.json').read_bytes()
    data,source=files(repo,content)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for name,body in data.items():
            with (dest/name).open('xb') as f:
                f.write(body)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(base=BASE,source=source,anchors=sha256(content).hexdigest(),sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))

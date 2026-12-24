"""Rebuild the 69k runtime byte for byte before moving a single path's restart point forward."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from more_build import files as original_risk,BASE,manifest
from wider_build import files as original_flat,PIN
from reach_parent import validate

RISK='08ea86ae88285ab0d4d4f2777b3d041f7623e34a537bc49fd5d02dc01240edaf'
FLAT='cfa9bba09914564d3a03b0fd4b1654bd35d7f00e61e21d87c99c3610ec5c1bb5'


def original(repo,flat):
    folder=repo/'official'
    if flat:
        content=(folder/'uniformParent69.json').read_bytes()
        data=original_flat(repo,content)
        source=PIN
    else:
        content=(folder/'finishParents65.json').read_bytes()
        data,source=original_risk(repo,content)
    result=dict(base=BASE,source=source,anchors=sha256(content).hexdigest(),sha=manifest(data))
    stamp=sha256((json.dumps(result,indent=2)+'\n').encode()).hexdigest()
    assert stamp==(FLAT if flat else RISK)
    return data,stamp


def files(repo,content):
    parent=json.loads(content)
    cfg=validate(parent)
    age,first,steps,count,offset=[cfg[k] for k in ('age','first','steps','count','offset')]
    m=parent['source']
    flat=m=='flatplain'
    data,stamp=original(repo,flat)
    def edit(key,*patches):
        src=data[key].decode()
        for old,new,*num in patches:
            assert src.count(old)==(num[0] if num else 1),(key,old,src.count(old))
            src=src.replace(old,str(new))
        ast.parse(src)
        data[key]=src.encode()

    meta=f"""# This path has one parent. Downstream scripts load the same immutable record.
from hashlib import sha256
from pathlib import Path
import json
from reach_parent import validate,REFERENCE,PILOT,UPDATES
_raw=Path(__file__).with_name("reach.json").read_bytes()
assert sha256(_raw).hexdigest()=="{sha256(content).hexdigest()}"
RECEIPT=json.loads(_raw)
_cfg=validate(RECEIPT)
NAME=RECEIPT["source"]
SOURCE=RECEIPT["job"]
CODE=RECEIPT["code"]
START=RECEIPT["actor"]
LR=RECEIPT["lr"]
TABLE=RECEIPT["table"]
RATIO=RECEIPT["ratio"]
PARENTS={{NAME:RECEIPT}}
SEEDS=({first},{first+1})
AGES=tuple(range({age+1000},{age+5001},1000))
"""
    ast.parse(meta)
    assert 'reach.json' not in data and 'reach_parent.py' not in data
    data['reach.json']=content
    data['reach_parent.py']=(repo/'official'/'reach_parent.py').read_bytes()
    data['wider_plan.py' if flat else 'more_plan.py']=meta.encode()
    edit('pool_schedule.py',('64k state',f'{age//1000}k state'),('==64001',f'=={age+1}'),
         ('==64000',f'=={age}'),('11272323072',count,2),('1280020',steps,2))
    edit('pool_runtime.py',('64k state',f'{age//1000}k state'))
    edit('search_trial.py',('64,000',f'{age:,}'),('==64001',f'=={age+1}'),
         ('self.first==70',f'self.first=={first}'))
    if flat:
        edit('flat_source.py',('64000',age,2),('11272323072',count),('1280020',steps))
    else:
        edit('grow_source.py',('fifth risk refresh','last pre-cooldown risk refresh'),
             ('risk-192000.pt','risk-128000.pt'),("meta['at']==192000","meta['at']==128000"),
             ('model_64000.pt',f'model_{age}.pt'),("state['iter']==64000",f"state['iter']=={age}"),
             ('11272323072',count),('1280020',steps),('(68,69)',f'({first-2},{first-1})'),
             ('[64000,128000,192000]','[64000,128000]'))
        edit('flow_fit.py',('SEED+320000+cohort.at',f'SEED+{offset}+cohort.at',2))
    return data,stamp


def build(repo,dest,content,create):
    data,stamp=files(repo,content)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,b in data.items():
            with (dest/k).open('xb') as f:
                f.write(b)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(base=BASE,source=stamp,anchors=sha256(content).hexdigest(),sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),Path(sys.argv[2]).read_bytes(),sys.argv[3]=='create'),indent=2))

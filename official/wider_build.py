"""Regenerate the running uniform control and change only the resumption inputs and horizon."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from flat_build import files as prior,manifest,BASE,PINS

PIN='ee6a231b26bb49fb6acd10123a1526487153f484cb2f5d5bf49c479b175628a7'


def files(repo,content):
    data=prior(repo)
    base=dict(base=BASE,screening=PINS['history'],sha=manifest(data))
    assert sha256((json.dumps(base,indent=2)+'\n').encode()).hexdigest()==PIN
    def edit(name,*pairs):
        src=data[name].decode()
        for a,b,*num in pairs:
            assert src.count(a)==(num[0] if num else 1),(name,a)
            src=src.replace(a,b)
        ast.parse(src)
        data[name]=src.encode()
    orig=data['flat_source.py'].decode()
    old=orig[orig.index("NAME="):orig.index('def law(')]
    edit('flat_source.py',(old,'from wider_plan import NAME,SOURCE,START,LR,TABLE,RATIO,PARENTS,SEEDS,PILOT,UPDATES\n\n\n'),
         ('58000','64000',2),('9699459072','11272323072'),('1160020','1280020'))
    edit('pool_runtime.py',('58k state','64k state'))
    edit('search_trial.py',('58,000','64,000'),('==58001','==64001'),
         ('self.first==68 and self.updates in (60,7000)','self.first==70 and self.updates in (36,5000)'))
    edit('pool_schedule.py',('58k state','64k state'),('==58001','==64001'),('==58000','==64000'),
         ('9699459072','11272323072',2),('1160020','1280020',2),
         ('OPEN={60:48,7000:6000}','OPEN={36:24,5000:4000}'),('trial.updates==60','trial.updates==36'))
    data['wider_plan.py']=(repo/'official'/'wider_plan.py').read_bytes()
    data['uniformParent69.json']=content
    return data


def build(repo,dest,create,content=None):
    if content is None:
        content=(repo/'official'/'uniformParent69.json').read_bytes()
    data=files(repo,content)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,v in data.items():
            with (dest/k).open('xb') as f:
                f.write(v)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert data==actual
    return dict(base=BASE,source=PIN,anchors=sha256(content).hexdigest(),sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(build(Path(__file__).resolve().parents[1],Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))

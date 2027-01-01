"""Single uninterrupted continuation of the audited official 97k policy to 120k."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from span_build import hashes
from stride_build import files as train_files, edit
from stride_review import files as audit_files, TRAIN
from stride_parent import validate

RECEIPT='d44a948c14658865103b4e755a3837d20ed3318b935412b84cc91fe1fbaa98b9'
BASE=97000
BUDGET=23000
AGES=tuple(range(98000,120001,1000))
HERE=Path(__file__).resolve().parent


def content(parent):
    assert sha256(parent).hexdigest()==RECEIPT
    cfg=validate(json.loads(parent))
    assert (cfg['age'],cfg['steps'],cfg['first'])==(BASE,1940020,86)
    data=train_files(HERE.parent,parent)
    # Keep the same adaptive scheduler and the original two rank streams for all updates.
    edit(data,'span_restore.py',('OPEN={36:36,4000:4000}','OPEN={36:36,23000:23000}'))
    return data


def review(pin):
    data=audit_files(pin)
    edit(data,'span_state.py',('range(98000,101001,1000)','range(98000,120001,1000)'),
         ('UPDATES=4000','UPDATES=23000'))
    edit(data,'span_transfer.py',("'stride101'","'summit120'"))
    return data


def verify(dest,data,create):
    if create:
        dest.mkdir(exist_ok=False)
        for k,v in data.items():
            path=dest/k
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:
                f.write(v)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(code=TRAIN,receipt=RECEIPT,sha=hashes(data))


def build(pin,folder,create):
    raw=(HERE/'strideParent97.json').read_bytes()
    if create:
        with pin.with_suffix('.commit').open('x') as f:
            print(TRAIN,file=f)
    assert pin.with_suffix('.commit').read_text().strip()==TRAIN
    results=[verify(pin,content(raw),create),verify(folder,review(pin),create)]
    for p,d in zip((pin,folder),results,strict=True):
        file=p.with_suffix('.json')
        if create:
            with file.open('x') as f:
                print(json.dumps(d,indent=2),file=f)
        assert d==json.loads(file.read_bytes())
    return json.loads(raw)


if __name__=='__main__':
    target,check,action=sys.argv[1:]
    assert action in ('create','check')
    result=build(Path(target),Path(check),action=='create')
    print(result['model']['sha'],BASE,BUDGET,AGES[-1])

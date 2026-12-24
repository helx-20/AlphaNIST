"""Produce a pinned 4,000-update official continuation using the original 59k→69k source."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from span_build import BASE,STAMP,hashes,files as baseline
from stride_parent import validate,BUDGET,PILOT

ORIGINAL='adae66aa94144303666b6e0bb45076849c72fb7fde1decac2a794fa33318e84c'


def edit(data,key,*changes):
    s=data[key].decode()
    for a,b,*count in changes:
        assert s.count(a)==(count[0] if count else 1),(key,a,s.count(a))
        s=s.replace(a,str(b))
    ast.parse(s)
    data[key]=s.encode()


def files(repo,raw):
    d=json.loads(raw)
    cfg=validate(d)
    age,count,steps,seed=[cfg[k] for k in ('age','count','steps','first')]
    data=baseline(repo)
    record=dict(base=BASE,stamp=STAMP,sha=hashes(data))
    assert sha256((json.dumps(record,indent=2)+'\n').encode()).hexdigest()==ORIGINAL
    assert 'stride_parent.py' not in data and 'stride.json' not in data
    data['stride_parent.py']=(repo/'official'/'stride_parent.py').read_bytes()
    data['stride.json']=raw
    src=data['span_restore.py'].decode()
    config=f"""from pathlib import Path
import json
from stride_parent import validate,check_path
_file=Path(__file__).with_name('stride.json')
assert digest(_file)=='{sha256(raw).hexdigest()}'
RECEIPT=json.loads(_file.read_bytes())
_cfg=validate(RECEIPT)
PARENT=RECEIPT['model']['sha']
SOURCE=RECEIPT['report']
START_LR=RECEIPT['lr']
OPEN={{{PILOT}:{PILOT},{BUDGET}:{BUDGET}}}
SEEDS=({seed},{seed+1})
BASE={age}
"""
    report="""def report(path,sheet):
    from light_report import checkpoint
    entry=check_path(path,sheet,RECEIPT)
    assert entry==dict(age=BASE,**checkpoint(path,BASE-53000,.006))
    source(path)
    return entry


def census(runner):
    raw=runner.env.unwrapped
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    slots=acc.sampled_slots.long()
    cells=acc.sampled_cells.long()
    assert cells.shape==slots.shape==(4096,)
    assert torch.equal(cells,acc.state_cell_indices[slots].long())
    return torch.bincount(cells.detach().cpu()%5,minlength=5).tolist()


"""
    edit(data,'span_restore.py',
         (src[src.index('PARENT='):src.index('SIM=')],config),
         (src[src.index('def report('):src.index('def bind(')],report),
         ('AdaptiveLongS70U',f'AdaptiveLongS{seed}U'),
         ('model_59000.pt',f'model_{age}.pt'),('9961603072',count,2),('1180020',steps,2),
         ('    st=source(path)\n    a=runner.alg',"""    report(path,Path(RECEIPT['stem']+'.json'))
    st=source(path)
    a=runner.alg"""),
         ('def schedule(alg,n,seed):','def schedule(alg,n,seed,reader):'),
         ('        return result',"""        if used%100==0 or used==n:
            event('LONG_ACTIVE',seed,used,*reader())
        return result"""))
    edit(data,'span_launch.py',('1180020',steps,2),('9961603072',count,2),
         ('==59001',f'=={age+1}'),('/model_59000.pt',f'/model_{age}.pt'),
         ('bind,schedule,stem','bind,schedule,stem,census'),
         ('complete=schedule(runner.alg,n,int(runner.env.unwrapped.cfg.seed))',
          'complete=schedule(runner.alg,n,int(runner.env.unwrapped.cfg.seed),lambda: census(runner))'))
    return data


def build(repo,dest,content,create):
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
    return dict(base=BASE,original=ORIGINAL,receipt=sha256(content).hexdigest(),sha=hashes(data))


if __name__=='__main__':
    doc,name,action=sys.argv[1:]
    assert action in ('create','check')
    print(json.dumps(build(Path(__file__).resolve().parents[1],Path(name),Path(doc).read_bytes(),
                           action=='create'),indent=2))

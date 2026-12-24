"""Build the prefix verifier and private milestone transfer for each official extension."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from span_build import hashes
from stride_build import edit
from stride_parent import validate,FIRST

TRAIN='1f71dea97216d34e53f6ed667afe1fb4cfa90d75'
SOURCES={
    'span_state.py':'12c16e7b85aa025ce5fc76616b5d9aaa3eef18e00c0ad539ce50db875fb4f7fa',
    'span_audit.py':'60b2918ed8f0ef8ff8b02c9c11a1378e24ace3c0a58157134b9e2037a243b870',
    'span_transfer.py':'01599d2015fb663f7b02efd088312b34104a90cb3cbb2a92c4e85af12003dbf4',
    'adaptive_audit.py':'8ab66934a2a097040c53ce0a29ceff951a15e183ce819f487145b3e667cc1b25',
    'pool_publish.py':'b98a0c84c2dcb703ee4e158e35da28bb5a9e38dda56187132bedd9c237b6f661',
}


def files(pin):
    repo=Path(__file__).resolve().parent
    data={k:(repo/k).read_bytes() for k in SOURCES}
    assert hashes(data)==SOURCES
    data['stride_counts.py']=(repo/'stride_counts.py').read_bytes()
    d=json.loads((pin/'stride.json').read_bytes())
    cfg=validate(d)
    age,steps,count=[cfg[k] for k in ('age','steps','count')]
    tag=cfg['job']
    assert pin.with_suffix('.commit').read_text().strip()==TRAIN
    edit(data,'span_state.py',
         (FIRST,TRAIN),('range(60000,69001,1000)',f'range({age+1000},{age+4001},1000)'),
         ('UPDATES=10000','UPDATES=4000'),('59001',age+1),
         ('9961603072',count,2),('1180020',steps,2),(' 59000 ',f' {age} '),
         ("    assert Path(a.split()[0]).parts[-2:]==('adaptiveParent_five_4096_0','model_59000.pt')",
          f"""    parent=Path(a.split()[0])
    assert parent.name=='model_{age}.pt' and parent.parent.name.endswith('_five_4096_0')
    assert parent.parent.parts[-5:-1]==('{tag}','logs','rsl_rl','nist')"""),
         ("w['at']+=5000","w['at']+=BASE-54000"),
         ('    total=dict(steps=tick*8192,done=int(counts[used-1,1]))',"""    from stride_counts import census
    active=census(log,first,SEEDS,used,windows,BASE)
    total=dict(steps=tick*8192,done=int(counts[used-1,1]))"""),
         ('first=first,total=total,windows=windows','first=first,total=total,windows=windows,occupancy=active'))
    edit(data,'span_audit.py',
         ("    assert a==b==root/'adaptive67'/'adaptiveParent_five_4096_0'/'model_59000.pt'",
          f"    assert a==b and a.name=='model_{age}.pt'"),
         ("report(a,a.with_name('AdaptiveS68U5000.json'))",f"report(a,Path('{tag}.json'))"))
    edit(data,'span_transfer.py',('59036',age+36,3),("'span69'",f"'stride{age//1000+4}'"))
    return data


def build(dest,pin,create):
    data=files(pin)
    if create:
        dest.mkdir(exist_ok=False)
        for key,val in data.items():
            with (dest/key).open('xb') as f:
                f.write(val)
    got={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
         if p.is_file() and '__pycache__' not in p.parts}
    assert got==data
    return dict(code=TRAIN,receipt=sha256((pin/'stride.json').read_bytes()).hexdigest(),sha=hashes(data))


if __name__=='__main__':
    target,pin,action=sys.argv[1:]
    assert action in ('create','check')
    print(json.dumps(build(Path(target),Path(pin),action=='create'),indent=2))

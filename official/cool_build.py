"""Build two isolated 1,000-update controls. Do not modify the screened or extended jobs."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from grow_build import files as grown
from replica_build import PINS,screening,manifest
from rolling_build import BASE,replace

GROW='54e89615bc5f1abf0c704294b1d4c6420af37ca47ba30b67a97a263c30e18b22'
KINDS={'direct':('poolplain',66,54000),'reclose':('growplain',68,58000)}


def original(repo,kind):
    if kind=='direct':
        return screening(repo,'fixed'),PINS['fixed']
    assert kind=='reclose'
    data=grown(repo)
    report=dict(base=BASE,screening=PINS['refresh'],sha=manifest(data))
    assert sha256((json.dumps(report,indent=2)+'\n').encode()).hexdigest()==GROW
    return data,GROW


def files(repo,kind):
    name,seed,_=KINDS[kind]
    data,source=original(repo,kind)
    def edit(k,src):
        ast.parse(src)
        data[k]=src.encode()
    src=data['search_trial.py'].decode()
    a=src.index('    def __post_init__(self):')
    b=src.index('    @property\n    def arm',a)
    edit('search_trial.py',src[:a]+f"""    def __post_init__(self):
        assert self.name=='{name}' and self.first=={seed} and self.updates in (40,1000)
        assert not self.offset

    @property
    def entropy(self):
        return 0.

"""+src[b:])
    src=data['pool_schedule.py'].decode()
    src=replace(src,'OPEN={36:24,5000:4000}' if kind=='direct' else 'OPEN={60:48,7000:6000}',
                'OPEN={40:0,1000:0}')
    src=replace(src,'alg.entropy_coef==trial.entropy==.006','alg.entropy_coef==trial.entropy==0.')
    src=replace(src,'trial.updates=='+('36' if kind=='direct' else '60'),'trial.updates==40')
    edit('pool_schedule.py',src)
    if kind=='reclose':
        src=data['flow_hook.py'].decode()
        src=replace(src,'trial.entropy==.006','trial.entropy==0.')
        src=replace(src,'self.cohorts=schedule(trial.updates)','self.cohorts=[]')
        src=replace(src,'assert self.index==3 and self.draw.at==[c.at for c in self.cohorts]',
                    'assert self.index==0 and not self.draw.at and not self.draw.order')
        src=replace(src,'assert self.observed==(3 if self.net is not None else -1)',
                    'assert self.observed==-1 and self.net is None')
        src=replace(src,'assert self.draw.order[-1]<self.draw.total',
                    'assert self.draw.total>4096 and len(self.draw.tables)==1')
        edit('flow_hook.py',src)
    else:
        # Match the accounting in the other control without changing its reset implementation.
        data['grow_source.py']=(repo/'official'/'grow_source.py').read_bytes()
        src=data['commit_guard.py'].decode()
        src=replace(src,'    splitter=None',"""    unwrapped_act=alg.act
    def tracked_act(obs):
        if ticks<32:
            from grow_source import first_draw
            return first_draw(unwrapped_act,obs,int(raw.cfg.seed),ticks,torch.device(env.device))
        return unwrapped_act(obs)
    alg.act=tracked_act
    splitter=None""")
        src=replace(src,'        before_update(alg,diagnostics.trial,ticks)',"""        if ticks==32:
            from grow_source import random_stamp
            event('GROW_BEFORE_UPDATE',int(raw.cfg.seed),random_stamp(torch.device(env.device)))
        before_update(alg,diagnostics.trial,ticks)""")
        edit('commit_guard.py',src)
        src=data['pool_runtime.py'].decode()
        i=src.index("    if stamp=='create':")
        j=src.index('    assert digest(path)==stamp',i)
        edit('pool_runtime.py',src[:i]+src[j:])
    return data,source


def build(repo,dest,kind,create):
    data,source=files(repo,kind)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for name,body in data.items():
            with (dest/name).open('xb') as f:
                f.write(body)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(base=BASE,source=source,kind=kind,sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),sys.argv[2],sys.argv[3]=='create'),indent=2))

"""Resume only the uniform control. Reconstruct and hash its deployed 54k training code first."""
import ast
import json
from pathlib import Path
import sys

from grow_build import trial,schedule
from replica_build import PINS,screening,manifest,adapt
from rolling_build import BASE,replace


def files(repo):
    data=screening(repo,'history')
    def edit(name,src):
        ast.parse(src)
        data[name]=src.encode()
    for k in ('grow_source.py','flat_source.py'):
        assert k not in data
        edit(k,(repo/'official'/k).read_text())
    def parents(src):
        return replace(src,'from grow_source import PARENTS','from flat_source import PARENTS')
    src=parents(trial(data['search_trial.py'].decode()))
    src=replace(src,"assert digest(Path(os.environ['NIST_BRANCH_CAUSE']))==PARENTS[t.name]['risk']",
                "raise AssertionError('uniform extension cannot split')")
    edit('search_trial.py',src)
    edit('pool_schedule.py',parents(schedule(data['pool_schedule.py'].decode())))
    src=adapt('pool_runtime.py',data['pool_runtime.py'].decode())
    src=replace(src,'from search_trial import Trial,SAFETY,START',"""from search_trial import Trial,SAFETY
from flat_source import START,before_first""")
    src=replace(src,'restores the official 54k state','restores the uniform 58k state')
    src=replace(src,'assert tick==self.draw.tick',"""assert tick==self.draw.tick
        if tick==0:
            before_first(self,slots,lineage,w,age)""")
    edit('pool_runtime.py',src)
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
    return data


def build(repo,dest,create):
    data=files(repo)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for name,body in data.items():
            with (dest/name).open('xb') as f:
                f.write(body)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert data==actual
    return dict(base=BASE,screening=PINS['history'],sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))

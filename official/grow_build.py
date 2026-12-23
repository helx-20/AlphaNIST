"""Reproduce the deployed update family first, then extend both pre-cooldown states."""
import ast
import json
from pathlib import Path
import sys

from replica_build import PINS,manifest,screening,adapt
from rolling_build import BASE,replace


def trial(src):
    src=replace(src,'from five_banks import OFFICIAL as START','from five_banks import OFFICIAL as START\nfrom grow_source import PARENTS')
    src=replace(src,'from 53,000','from 58,000')
    a=src.index('        assert self.name in METHODS')
    b=src.index('    @property',a)
    src=src[:a]+"""        assert self.name in PARENTS and not self.offset
        assert self.first==68 and self.updates in (60,7000)

"""+src[b:]
    src=replace(src,'assert digest(model)==START',"assert digest(model)==PARENTS[t.name]['actor']")
    src=replace(src,"digest(Path(os.environ['NIST_BRANCH_CAUSE']))==SAFETY",
                "digest(Path(os.environ['NIST_BRANCH_CAUSE']))==PARENTS[t.name]['risk']")
    return replace(src,'runner.current_learning_iteration==54001','runner.current_learning_iteration==58001')


def runtime(src):
    src=adapt('pool_runtime.py',src)
    src=replace(src,'from search_trial import Trial,SAFETY,START',"""from search_trial import Trial,SAFETY
from grow_source import PARENTS,parent_risk,before_reset,first_batch""")
    src=replace(src,'restores the official 54k state','restores the corresponding 58k state')
    src=replace(src,'digest(Path(checkpoint))==START',"digest(Path(checkpoint))==PARENTS[trial.name]['actor']")
    src=replace(src,'def start_pool(self,scores,stamp,error):','def start_pool(self,scores,stamp,error,name,model):')
    src=replace(src,'self.proposal=dict(reference=stamp,model=SAFETY,global_mass=.5)',
                """self.proposal=dict(reference=stamp,global_mass=.5)
        before_reset(self,name,model)""")
    src=replace(src,'assert tick==self.draw.tick',"""assert tick==self.draw.tick
        if tick==0:
            first_batch(self,slots,lineage,w,age)""")
    src=replace(src,'scores,stamp,error=fixed_scores(root,target.seed,trial,x,y)',
                """_,stamp,error=fixed_scores(root,target.seed,trial,x,y)
    # The original network above probes only reference input equivalence.
    saved=parent_risk(root,trial.name,stamp)""")
    src=replace(src,'a.split_net=net',"""net.load_state_dict(saved['model'],strict=True)
        a.split_net=net""")
    src=replace(src,"event('CAUSE_START',target.seed,SAFETY,'safety')",
                "event('CAUSE_START',target.seed,PARENTS[trial.name]['risk'],'safety')")
    return replace(src,'target.start_pool(scores,stamp,error)',
                   "target.start_pool(saved['scores'],stamp,error,trial.name,saved['model'])")


def feedback(src):
    src=adapt('flow_hook.py',src)
    src=replace(src,"self.model=load(path)['model']", """self.model=target.parent_model
        self.observed=-1""")
    return replace(src,"assert self.index==2 and self.draw.at==[c.at for c in self.cohorts]",
                   """assert self.index==3 and self.draw.at==[c.at for c in self.cohorts]
        assert self.observed==(3 if self.net is not None else -1)""")


def guard(src):
    # The updated safety model lives in the previous job. The unchanged time model
    # remains with the archived reference classifiers, outside the job directory.
    src=replace(src,"Path(os.environ['NIST_BRANCH_CAUSE']).with_name('StableAhead8.pt')",
                "Path(os.environ['NIST_RISK_PREFIX']).with_name('StableAhead8.pt')")
    src=replace(src,'        return unwrapped_act(obs)',"""        if ticks<32:
            from grow_source import first_draw
            return first_draw(unwrapped_act,obs,int(raw.cfg.seed),ticks,torch.device(env.device))
        return unwrapped_act(obs)""")
    src=replace(src,'        before_update(alg,diagnostics.trial,ticks)',"""        if ticks==32:
            from grow_source import random_stamp
            event('GROW_BEFORE_UPDATE',int(raw.cfg.seed),random_stamp(torch.device(env.device)))
        before_update(alg,diagnostics.trial,ticks)""")
    return replace(src,'probabilities=reset_info.split_net(features).softmax(1)',
                   """probabilities=reset_info.split_net(features).softmax(1)
                from grow_source import first_score
                first_score(feedback,reset_info.split_net,ticks,probabilities)""")


def schedule(src):
    src=replace(src,'official five-task 54k','five-task 58k')
    src=replace(src,'from five_banks import OFFICIAL','from grow_source import PARENTS')
    src=replace(src,'PARENT_LR=5.0625003495952114e-05\nOPEN={36:24,5000:4000}','OPEN={60:48,7000:6000}')
    src=replace(src,'path=Path(checkpoint)',"""path=Path(checkpoint)
    OFFICIAL=PARENTS[trial.name]['actor']
    PARENT_LR=PARENTS[trial.name]['lr']""")
    src=replace(src,'==54001','==58001')
    src=replace(src,'==54000','==58000')
    src=src.replace('1080020','1160020').replace('8650883072','9699459072')
    return replace(src,'trial.updates==36','trial.updates==60')


def paths(src):
    src=replace(src,'if n==36:', 'if n==60:')
    src=replace(src,'(512,1024)','(512,1024,1536)')
    src=replace(src,'assert n==5000','assert n==7000')
    return replace(src,'(64000,128000)','(64000,128000,192000)')


def fit(src):
    # Number the shuffle stream by elapsed steps since 54k, including the original two fits.
    assert src.count('SEED+cohort.at')==2
    return src.replace('SEED+cohort.at','SEED+128000+cohort.at')


def files(repo):
    items=screening(repo,'refresh')
    changes={'search_trial.py':trial,'pool_runtime.py':runtime,'flow_hook.py':feedback,
             'pool_schedule.py':schedule,'commit_guard.py':guard,'five.py':lambda x:x,
             'flow_paths.py':paths,'flow_fit.py':fit}
    for name,change in changes.items():
        src=change(items[name].decode())
        src=src.replace('flowplain','growplain').replace('flowtree','growtree')
        ast.parse(src)
        items[name]=src.encode()
    assert 'grow_source.py' not in items
    items['grow_source.py']=(repo/'official'/'grow_source.py').read_bytes()
    return items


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
    assert actual==data
    return dict(base=BASE,screening=PINS['refresh'],sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))

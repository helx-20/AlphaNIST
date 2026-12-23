"""Construct a separate training tree, with exactly the same physics, PPO and entropy schedule."""
import ast
import hashlib
import json
from pathlib import Path
import sys

from flow_build import files as evolving
from rolling_build import BASE,insert,replace


def files(repo):
    items=evolving(repo)
    for name in ('flow_hook.py','flow_paths.py','flow_fit.py'):
        del items[name]
    for name in ('search_trial.py','five.py','pool_runtime.py','commit_guard.py'):
        src=items[name].decode()
        group="'flowplain','flowtree'"
        assert group in src
        src=src.replace(group,"'histplain','histtree','histlight','flatplain'")
        if name=='search_trial.py':
            src=replace(src,"'flowplain',*ONLINE","'histplain','flatplain',*ONLINE")
            src=replace(src,"Trial('flowplain',self.first,self.updates)",
                        "Trial('flatplain' if self.name=='flatplain' else 'histplain',self.first,self.updates)")
            src=replace(src,"'flowtree',*SCORED","'histtree','histlight',*SCORED")
        if name=='pool_runtime.py':
            src=replace(src,'from flow_draw import Evolving as PoolStarts','from catalog_draw import Adaptive as PoolStarts')
            src=insert(src,'        self.mode=trial.arm','        self.method=trial.name')
            src=insert(src,'    def start_pool(self,scores,stamp,error):',
                       """        if self.method=='flatplain':
            scores=torch.ones_like(scores)
        from catalog_memory import DIVISORS""")
            src=replace(src,'self.proposal=dict(reference=stamp,model=SAFETY,global_mass=.5)',
                        """self.proposal=dict(reference=stamp,model=SAFETY,global_mass=0. if self.method=='flatplain' else .5,
                           method=self.method,split_divisor=DIVISORS[self.method])""")
        if name=='commit_guard.py':
            i=src.index('    from flow_hook import Feedback')
            j=src.index('    alg.act=tracked_act',i)+len('    alg.act=tracked_act')
            src=src[:i]+"""    from catalog_hook import History
    feedback=History(diagnostics.trial,target,env.device,int(raw.cfg.seed))"""+src[j:]
            src=replace(src,"                assert diagnostics.trial.name=='flowtree'",
                        "                assert diagnostics.trial.name in ('histtree','histlight')")
            src=replace(src,'                light_period,quota=schedule(name)',
                        """                strength='narrow' if diagnostics.trial.name=='histlight' else name
                light_period,quota=schedule(strength)""")
            src=replace(src,'partial(LightAudit,method=name)','partial(LightAudit,method=strength)')
            src=replace(src,'                        feedback.copy(ticks,p.src[p.owner],p.dst)\n','')
            src=replace(src,"""                    feedback.close(ticks,cover.roots[(ticks-1)%32],tree_age,slots,cells%5,
                                   w,lineage,done,done & ~(success & ~fail),fail)""",
                        """                    feedback.close(ticks,cover.roots[(ticks-1)%32],slots,lineage,done,
                                   done & ~(success & ~fail))""")
        assert 'flowtree' not in src and 'flowplain' not in src
        ast.parse(src)
        items[name]=src.encode()
    for name in ('catalog_memory.py','catalog_hook.py','catalog_draw.py','global_prior.py'):
        assert name not in items
        items[name]=(repo/'official'/name).read_bytes()
        ast.parse(items[name])
    return items


def build(repo,dest,create):
    items=files(repo)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for p,b in items.items():
            with (dest/p).open('xb') as f:
                f.write(b)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert items==actual
    return dict(base=BASE,sha={k:hashlib.sha256(v).hexdigest() for k,v in sorted(items.items())})


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(build(Path(__file__).resolve().parents[1],Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))

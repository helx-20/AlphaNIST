"""Create a separate training pin. Keep the fixed-score runs unmodified."""
import ast
from pathlib import Path
import hashlib
import sys
import json

from pool_build import files as fixed
from rolling_build import BASE,insert,replace


def files(repo):
    items=fixed(repo)
    for name in ('search_trial.py','five.py','pool_runtime.py','commit_guard.py'):
        src=items[name].decode()
        assert 'poolplain' in src and 'pooltree' in src
        src=src.replace('poolplain','flowplain').replace('pooltree','flowtree')
        if name=='pool_runtime.py':
            src=replace(src,'from pool_draw import PoolStarts','from flow_draw import Evolving as PoolStarts')
            i=src.index("    if stamp=='create':")
            j=src.index('    assert digest(path)==stamp',i)
            src=src[:i]+src[j:]
            src=replace(src,'lineage*self.draw.ratio[slots]','lineage*self.draw.mass(slots,root)')
        if name=='commit_guard.py':
            src=insert(src,'    splitter=None',
                       """    from flow_hook import Feedback
    feedback=Feedback(diagnostics.trial,target,env.device,int(raw.cfg.seed))
    unwrapped_act=alg.act
    def tracked_act(obs):
        feedback.observe(ticks,obs,raw.episode_length_buf,cover.root)
        return unwrapped_act(obs)
    alg.act=tracked_act""")
            src=insert(src,'                        splitter.copy(p.src[p.owner],p.dst,obs)',
                       '                        feedback.copy(ticks,p.src[p.owner],p.dst)')
            src=replace(src,'w = lineage*target.draw.ratio[slots]',
                        'w = lineage*target.draw.mass(slots,cover.root)')
            src=insert(src,'                    cover.record(ticks,slots,done,fail)',
                       """                    feedback.close(ticks,cover.roots[(ticks-1)%32],tree_age,slots,cells%5,
                                   w,lineage,done,done & ~(success & ~fail),fail)""")
            src=insert(src,'            draws.finish_update(ticks,multi,primary)',
                       '        feedback.update(ticks)')
            src=insert(src,'        tail = True','        feedback.finish()')
        ast.parse(src)
        items[name]=src.encode()
    for name in ('flow_draw.py','flow_paths.py','flow_hook.py','flow_fit.py'):
        assert name not in items
        if name=='flow_fit.py':
            src=(repo/'official'/'rolling_fit.py').read_text()
            src=replace(src,'from rolling_samples import','from flow_paths import')
            src=replace(src,'One episode contributes p/q times','One terminal path contributes (p/q) times its lineage weight times')
            items[name]=src.encode()
        else:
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

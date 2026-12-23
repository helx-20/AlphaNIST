"""Make a sealed three-treatment trainer for each of the two late-cycle risk models."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from finish_lock import expand,TRIALS
from match_build import COOLED,original,BASE,manifest,replace

PAIR="('growplain','growtree')"


def update(src,old,new,n):
    assert src.count(old)==n,(old,n,src.count(old))
    return src.replace(old,new)


def files(repo,anchors):
    entries=expand(anchors)
    data=original(repo)
    def read(name):
        return data[name+'.py'].decode()
    def edit(name,src):
        ast.parse(src)
        data[name+'.py']=src.encode()

    src=read('search_trial')
    src=replace(src,"'growplain','growtree','ordinary'","*PARENTS,'ordinary'")
    src=replace(src,"self.name=='growplain' and self.first==68","self.name in PARENTS and self.first==152")
    src=replace(src,"return 'control' if self.name in ('ordinary','reference','growplain',*ONLINE) else 'tree'",
                "return PARENTS[self.name]['mode']")
    src=replace(src,"return Trial('growplain',self.first,self.updates)",
                "return Trial(self.name[:-1]+'b',self.first,self.updates) if self.arm=='tree' else self")
    src=update(src,PAIR,'PARENTS',3)
    src=replace(src,"if t.name in ('mean','growtree',*SCORED,*TUNED):","if t.arm=='tree':")
    src=replace(src,'==58001','==64001')
    edit('search_trial',src)

    src=read('commit_guard')
    src=replace(src,PAIR,repr(TRIALS))
    src=replace(src,"diagnostics.trial.name=='growtree'","diagnostics.trial.arm=='tree'")
    edit('commit_guard',src)
    edit('five',replace(read('five'),PAIR,repr(TRIALS)))

    # Keep before/after RNG hashes, fingerprints of the sampled actions and actual safety scores.
    src=read('grow_source')
    src=src[:src.index('PARENTS=')]+'PARENTS='+repr(entries)+'\n'+src[src.index('REFERENCE='):]
    src=src[:src.index('def verify_origin(')]
    src=replace(src,'Bind each private extension to its own pre-cooldown policy and second risk refresh.',
                'Frozen 64k parents, including the fifth risk refit. The training arms vary reset sampling and branching.')
    src=replace(src,'PILOT=60\nUPDATES=7000\nAGES=tuple(range(59000,65001,1000))',
                'PILOT=40\nUPDATES=1000\nAGES=(65000,)')
    src=replace(src,"/'risk-128000.pt'","/'risk-192000.pt'")
    src=replace(src,"meta['at']==128000","meta['at']==192000")
    src=replace(src,'    check_law(name,d.p,d.q,d.ratio)',"""    check_law(name,d.p,d.q,d.ratio)
    assert target.mode==entry['mode'] and target.proposal['global_mass']==(0. if entry['uniform'] else .5)
    if entry['uniform']:
        from flat_source import law
        law(d.p,d.q,d.ratio)""")
    src=replace(src,'    check_law(target.origin,d.p,d.q,d.ratio)',"""    check_law(target.origin,d.p,d.q,d.ratio)
    if PARENTS[target.origin]['uniform']:
        assert torch.equal(ids,(u*262144).long())""")
    edit('grow_source',src)
    edit('flat_source',(repo/'official'/'flat_source.py').read_text())

    # Initialize the actual law before allocating the CDF or drawing the first reset.
    src=replace(read('pool_draw'),'def __init__(self,cells,seed,risk):','def __init__(self,cells,seed,risk,uniform=False):')
    src=replace(src,'p,q=score_table(cells.cpu(),risk)',"""p,q=score_table(cells.cpu(),risk)
        if uniform:
            from flat_source import law
            q=torch.full_like(p,1./len(p))
            law(p,q,(p/q).float())""")
    edit('pool_draw',src)
    src=replace(read('flow_draw'),'def __init__(self,cells,seed,risk):','def __init__(self,cells,seed,risk,uniform=False):')
    edit('flow_draw',replace(src,'super().__init__(cells,seed,risk)','super().__init__(cells,seed,risk,uniform)'))
    src=replace(read('pool_runtime'),PAIR,'PARENTS')
    src=replace(src,'58k state','64k state')
    src=replace(src,'self.draw=PoolStarts(a.state_cell_indices,self.seed+760000,scores)',"""uniform=PARENTS[name]['uniform']
        self.draw=PoolStarts(a.state_cell_indices,self.seed+760000,scores,uniform)""")
    edit('pool_runtime',replace(src,'global_mass=.5','global_mass=0. if uniform else .5'))

    src=replace(read('flow_hook'),PAIR,repr(TRIALS))
    edit('flow_hook',replace(src,'assert self.observed==-1 and self.net is None',
                             'assert self.observed==(0 if self.net is not None else -1)'))
    src=replace(read('pool_schedule'),'58k state','64k state')
    for a,b,n in [('58001','64001',1),('58000','64000',1),('1160020','1280020',2),('9699459072','11272323072',2)]:
        src=update(src,a,b,n)
    edit('pool_schedule',src)
    return data


def build(repo,dest,create):
    path=repo/'official'/'finishParents65.json'
    content=path.read_bytes()
    anchors=json.loads(content)
    data=files(repo,anchors)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,body in data.items():
            with (dest/k).open('xb') as f:
                f.write(body)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(base=BASE,source=COOLED,anchors=sha256(content).hexdigest(),sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(build(Path(__file__).resolve().parents[1],Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))

"""Apply a natural-replacement overlay to the already verified GP72 open runtime."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

import reach_build

CONTROL='8de944385c96550f4fbf9c4cc5b9f3531d9eae26888d4a398ba960728391381a'
RECEIPT='7b6895a0759926b7cd2d1b0d3e2636d16142ee3f95cf22480c1d145639313fec'
FRESH='0bd2ba567f6e929344db2a855df401d810ae23e990df2d1b79bd3b7721bd180c'
RULES=('weighted','mixture','duration','head','price')


def encode(result):
    return (json.dumps(result,indent=2)+'\n').encode()


def make(repo,tag,rule,limit):
    assert rule in RULES and tag.isalpha() and tag.isascii() and tag.islower()
    assert 1<=limit<=128
    folder=repo/'official'
    content=(folder/'reachgrowplain72.json').read_bytes()
    assert sha256(content).hexdigest()==RECEIPT
    data,source=reach_build.files(repo,content)
    original=dict(base=reach_build.BASE,source=source,anchors=RECEIPT,sha=reach_build.manifest(data))
    assert sha256(encode(original)).hexdigest()==CONTROL
    assert json.loads(content)['source']=='growplain'
    allowed={'more_plan.py','grow_source.py','search_trial.py','pool_runtime.py','commit_guard.py'}
    files=('fresh_split.py','renew_split.py')
    if rule in ('duration','head','price'):
        files+=('cycle_rule.py','renew_rank.py','fork_head.py')
    for key in files:
        assert key not in data
        data[key]=(folder/key).read_bytes()
    assert sha256(data['fresh_split.py']).hexdigest()==FRESH and 'renew_plan.py' not in data
    data['renew_plan.py']=f"TAG={tag!r}\nRULE={rule!r}\nLIMIT={limit}\n".encode()

    def edit(key,*pairs):
        s=data[key].decode()
        for a,b in pairs:
            assert s.count(a)==1,(key,a)
            s=s.replace(a,b)
        data[key]=s.encode()

    edit('more_plan.py',('NAME=RECEIPT["source"]',"assert RECEIPT['source']=='growplain'\nNAME='growtree'"))
    edit('grow_source.py',("mode='control' if name=='growplain' else 'tree'",
                           "assert name=='growtree' and entry['source']=='growplain'\n    mode='control'"))
    edit('search_trial.py',("family='Extend' if self.offset else 'Search'",
                            "from renew_plan import TAG\n        family='Renew'"),
         ('{family}{self.name.capitalize()}','{family}{TAG.capitalize()}'))
    edit('pool_runtime.py',('from pool_split import Tickets','from renew_split import ReplacementLog as Tickets'),
         ('        self.draw.tick=tick+1',
          '        self.tickets.count_starts(tick,age)\n        self.draw.tick=tick+1'),
         ("        with (self.folder/f'pool-{self.seed}.pt').open",
          """        last=int((self.raw.episode_length_buf==0).sum())
        assert extra['acted']+extra['skipped']+last==self.draw.total
        extra['unacted']=last
        event('RENEW_ACCOUNT',self.seed,self.draw.total,extra['acted'],extra['skipped'],last)
        with (self.folder/f'pool-{self.seed}.pt').open"""))

    text=data['commit_guard.py'].decode()
    def section(start,end,replacement):
        nonlocal text
        assert text.count(start)==text.count(end)==1,(start,end)
        lo=text.index(start)
        hi=text.index(end,lo)
        text=text[:lo]+replacement+text[hi:]
    section('        from split_plan import plan,transfer','        splitter=Clone(raw)',
            """        from pool_clone import MixedClone as Clone
        from renew_plan import TAG,RULE,LIMIT
        from renew_split import RenewalAudit,allocate,values
        from light_split import transfer as tree_transfer
        tree=getattr(reset_info,'recursive_split',False)
        assert tree and light and not joint and not scored and cover is not None
        assert diagnostics.trial.name=='growtree' and diagnostics.pool is not None
        light_period=8
        audit=RenewalAudit(env.num_envs,env.device,os.environ['NIST_SPLIT_AUDIT'],method=RULE)
        audit.slots=target.slots
        ranker=None
        if RULE in ('duration','head'):
            from renew_rank import Ranker
            ranker=Ranker(RULE,target.parent_model,env.device)
        if RULE=='mixture':
            from temporal_rank import TemporalRank
            ranker=TemporalRank('softtime',Path(os.environ['NIST_RISK_PREFIX']).with_name('StableAhead8.pt'),env.device)
        event('RENEW_TREE',raw.cfg.seed,TAG,RULE,LIMIT,light_period,int(raw.cfg.seed)+820000,flush=True)
""")
    section('                scores=probabilities[:,1]','                if ticks%3200==0 or ticks==period:',
            """                task=reset_info.sampled_cells%5
                age=raw.episode_length_buf
                slots=reset_info.sampled_slots
                weight=reset_info.episode_ratio
                birth=target.draw.mass(slots.long(),cover.root)
                controlled=RULE in ('duration','head')
                if controlled:
                    scores,static,pred,v=ranker.rank(alg,features,obs,age,birth)
                else:
                    mixed=ranker.score(features,probabilities[:,1]) if ranker is not None else None
                    scores=values(RULE,probabilities,mixed,birth)
                p,budget=allocate(task,age,weight,scores,coin,LIMIT,restricted=controlled)
                if controlled:
                    target.tickets.panel(ticks,p,birth,features,age,static,pred,v)
                audit.inspect(p)
                target.tickets.record(ticks,scores,p,budget,age,slots,cover.root,birth,probabilities)
                if len(p.src):
                    diagnostics.pool.record(ticks,p)
                    ids=audit.open(ticks,task,age,scores,weight,p,slots,alg.storage)
                    splitter.copy(p.src,p.dst,obs)
                    feedback.copy(ticks,p.src,p.dst)
                    cover.copy(p.src,p.dst)
                    tree_transfer(weight,last,p)
                    audit.check_transfer(weight,ids,slots,alg.storage)
                    branches+=len(p.dst)
""")
    if rule=='price':
        assert tag==rule and limit==20
        assert text.count("RULE in ('duration','head')")==2
        text=text.replace("RULE in ('duration','head')","RULE in ('duration','head','price')")
        edit('renew_rank.py',
             ("assert rule in ('duration','head')","assert rule=='price'"),
             ('    y=merit(pred,weight)',"""    torch._assert_async(((weight>0)&(weight<2.097)).all(),'invalid importance weight')
    y=(pred[:,0]*weight.double().square()-89.64052278119091*pred[:,1]).clamp_min(0.)"""))
        edit('renew_split.py',
             ("    wish=min(limit,len(active))","""    assert restricted
    ranked=ranked[score[ranked]>0]
    wish=min(limit,len(ranked))"""))
    data['commit_guard.py']=text.encode()
    for key,value in data.items():
        if key.endswith('.py'):
            ast.parse(value,filename=key)
    result=reach_build.manifest(data)
    assert {key for key,value in original['sha'].items() if result[key]!=value}==allowed
    return data,dict(control=CONTROL,anchors=RECEIPT,tag=tag,rule=rule,limit=limit,sha=result)


def build(repo,dest,tag,rule,limit,create):
    data,report=make(repo,tag,rule,limit)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,b in data.items():
            with (dest/k).open('xb') as f:
                f.write(b)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return report


if __name__=='__main__':
    assert len(sys.argv)==6 and sys.argv[5] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),
                           sys.argv[5]=='create'),indent=2))

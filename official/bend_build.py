"""Compose the sealed dynamic restart trainer with four-block inclusion sampling."""
from hashlib import sha256
from pathlib import Path
import ast,json,re,sys

from dense_build import HERE,edit,write
from seven_build import pinned
from bend_clock import insert_replay

RULES={'bendw':'focus','bendr':'uniform'}
RELEASE={'road116stepwisev1':'c11a628c896b5e7f0cd9e4e8a8ad88817049a3233e13f70ab5a9b8a7e98387ac',
         'pick88wpickv1':'bfaeb31678805c645f2da4f6ffdc14798b24d3022eb1f0680618f39738699cbc'}
PLAN='b891d46c21e8e91b8304e60542edad95dcb4030f0880f3b7bcbcb0ec3890e37e'
CONTROL='18a613e88ef30c10cf5428cf4e5bef66ea2a70a78e5c683530a87e1b9918daeb'
PARENT='433aeb84e4c85461406d2612bf86a7002f280d4a94febea788dfacee4e0375be'
ADD=('balance_feature.py','balance_pool.py','packet_rollout.py','wpick_rollout.py','pick_select.py')
CHANGE={'search_trial.py','pool_runtime.py','pool_schedule.py','flow_paths.py','risk_coverage.py',
        'commit_guard.py','clock_state.py'}


def original(name):
    audit='audit'+name+'r1'
    raw=Path(name+'.sha').read_bytes()
    assert sha256(raw).hexdigest()==RELEASE[name]
    index={name:{},audit:{}}
    for line in raw.decode().splitlines():
        expected,f=line.split()
        body=Path(f).read_bytes()
        assert sha256(body).hexdigest()==expected
        if '/' in f:
            d,k=f.split('/',1)
            assert k not in index[d]
            index[d][k]=body
    rev=Path(name+'.commit').read_text().strip()
    assert re.fullmatch('[a-f0-9]{40}',rev)
    return index[name],index[audit],rev


def multiple(d,f,*changes):
    body=d[f].decode()
    for old,new,n in changes:
        assert body.count(old)==n,(f,old,body.count(old))
        body=body.replace(old,new)
    ast.parse(body)
    d[f]=body.encode()


def training(t,w,tag):
    a=dict(t)
    assert not set(ADD)&a.keys() and 'bend_clock.py' not in a
    a.update({k:w[k] for k in ADD})
    a['bend_clock.py']=(HERE/'bend_clock.py').read_bytes()
    method=RULES[tag]
    edit(a,'search_trial.py',("family='Extend' if self.offset else 'Stepwise'","family='"+tag.capitalize()+"'"),
         ('tick!=self.trial.updates*32','tick!=self.trial.updates*128'))
    edit(a,'pool_runtime.py',('trial.updates*32,6','trial.updates*128,6'))
    edit(a,'pool_schedule.py',('ticks==32*step','ticks==128*step'),('step*32==ticks','step*128==ticks'))
    edit(a,'flow_paths.py',('for t in (512,1152)','for t in (2048,4608)'),
         ('for t in (64000,128000)','for t in (256000,512000)'))
    edit(a,'risk_coverage.py',
         ('self.ticks==(len(self.steps)+1)*len(self.roots)','self.ticks==4*(len(self.steps)+1)*len(self.roots)'),
         ('rows=[len(self.steps)*n+select,','rows=[self.source_index.flatten()[select],'),
         ('ticks==self.ticks==len(self.steps)*len(self.roots)','ticks==self.ticks==4*len(self.steps)*len(self.roots)'))
    edit(a,'commit_guard.py',
         ('    alg.act=tracked_act',"""    from wpick_rollout import Intake
    assert target.mode=='control' and official and cover is not None and not hasattr(reset_info,'split_net')
    packet=Intake(alg,draws,diagnostics.trial,dist.get_rank(),'"""+method+"""',target.folder)
    packet.verify_dones=recovery.verify_dones
    def with_candidates(obs):
        if ticks%128==0:
            obs=packet.collect(obs,tracked_act,guarded)
        return tracked_act(obs)
    alg.act=with_candidates"""),
         ('        if ticks==32:\n            from grow_source import random_stamp',
          """        packet.choose(ticks)
        if ticks==128:
            from grow_source import random_stamp"""),
         ('draws.finish_update(ticks,multi,primary)','draws.finish_update(ticks//4,multi,primary)'),
         ('        feedback.finish()','        packet.finish(ticks)\n        feedback.finish()'))
    edit(a,'packet_rollout.py',('            self.pool.keep_and_clear(alg.storage,self.draw)',
         '            self.verify_dones(alg.storage)\n            self.pool.keep_and_clear(alg.storage,self.draw)'))
    # A quadruple intake can exceed the original 131072-slot cache. Always retain exact
    # values on the host and allocate one three-frame entry per possible initial state.
    edit(a,'clock_state.py',('CAPACITY=131072','CAPACITY=SIZE'),
         ('torch.empty((CAPACITY,3,self.width),device=self.raw.device)',
          "torch.empty((CAPACITY,3,self.width),device='cpu',dtype=self.ring.dtype)"),
         ('val=self.cache[ptr,lead[k]//4]','val=self.cache[ptr.cpu(),(lead[k]//4).cpu()].to(self.raw.device)'),
         ('where=self.bank.pointer[slot[keep]]','where=self.bank.pointer[slot[keep]].cpu()'),
         ('self.cache[where,j]=src','self.cache[where,j]=src.cpu()'))
    f='wpick_rollout.py'
    edit(a,f,('from pick_select import','from bend_clock import packed\nfrom pick_select import'),
         ('1<=step<=2000','1<=step<=4000'),('step+2000','step+28000'),
         ('stats=dict(step=step','stats=dict(lost=packed(pool.bank),step=step'))
    if method=='uniform':
        multiple(a,f,("method=='focus'","method=='uniform'",2))
        edit(a,f,('pi=focus(aux.numpy())','pi=np.full(len(w),.25,dtype=np.float64)'))
    assert {k for k in t if a[k]!=t[k]}==CHANGE
    assert a['weighted_ppo.py']==t['weighted_ppo.py']
    assert a['commit_guard.py'].count(b'update=lambda:weighted_update(alg)')==1
    return a


def proof_files(base,addon,tag,rev,old):
    proof={f:base[f] for f in ('global_audit.py','global_replay.py','flow_proof.py','clock_check.py','pool_publish.py')}
    assert set(addon)=={'wpick_replay.py','wpick_transfer.py','wpick_review.py','wpick_state.py','pick_bracket.py'}
    proof.update(addon)
    insert_replay(proof,tag=='bendr')
    state='wpick_state.py'
    edit(proof,state,("METHODS={'wpick':'focus'}","METHODS="+repr({tag:RULES[tag]})),
         ('AGES=(87000,88000)','AGES=(113000,114000,115000,116000)'),
         ('UPDATES=2000','UPDATES=4000'),('SEEDS=(82,83)','SEEDS=(94,95)'),
         ("TRAIN='"+old+"'","TRAIN='"+rev+"'"),('S82U','S94U'),
         ('1720020 17039491072','2240020 23855235072'),('else [256000]','else [256000,512000]'))
    multiple(proof,state,('86000','112000',8),('86001','112001',2))
    f='wpick_review.py'
    src=base['more_audit.py'].decode()
    runtime=src[src.index('def check_runtime'):src.index('def first_draws')].replace('[64000,128000]','[256000,512000]')
    first=src[src.index('ref.update('):src.index('model=entry',src.index('ref.update('))]
    edit(proof,f,('def first_draws',runtime+'def first_draws'),
         ('from pool_catalog import check,score_table','from pool_catalog import check\nfrom dense_bag import score_table'),
         ('ref.update(',first),('86000+n','112000+n'),('33000,.006','59000,.006'),
         ('1720020','2240020'),('454731+960000','454731+1856000'),
         ('evidence(data,82)','evidence(data,94)'),("tag=='wpick' and int(n) in (36,2000)",
             "tag in METHODS and int(n) in (36,4000)"))
    multiple(proof,f,('Trial(name,82,','Trial(name,94,',2))
    f='wpick_transfer.py'
    multiple(proof,f,('86036','112036',2),('33036','59036',1),("'pick88'","'bend116'",1))
    f='pick_bracket.py'
    raw=proof[f].decode()
    edit(proof,f,(raw[:raw.index('import json')],'"""Require a common start, seed and first action before a single PPO update."""\n'),
         (raw[raw.index('BASES='):raw.index('\n\n\ndef ordinary')],"BASES={94:'"+CONTROL+"'}"),
         ('SearchGrowplainS','StepwiseGrowplainS'),
         ('# The parent policy and risk scores have changed. Compare uniform draws before CDF mapping.',
          "assert doc['parent']==base['parent'] and doc['initial']==base['initial'] and doc['first']==base['first']"),
         ("base['actions'],first,False)","base['actions'],first,False,True)"),
         ('compare(pilot,base,first,False)','compare(pilot,base,first,False,True)'),
         ("            if pilot is not None and t==0:", "            if t==0:\n                ok=ok and x==r['actions'][0]\n            if pilot is not None and t==0:"),
         ('n in (36,2000)','n in (36,4000)'),('n==2000','n==4000'))
    return proof


def derive(tag,k,rev):
    assert tag in RULES and type(k)is int and k==112 and re.fullmatch('[a-f0-9]{40}',rev)
    t,base,initial=original('road116stepwisev1')
    w,addon,old=original('pick88wpickv1')
    entry=json.loads(t['reach.json'])
    assert entry['dataset']=='stepwise' and entry['age']==112000 and entry['job']=='StepwiseGrowplainS92U4000'
    assert sha256(t['reach.json']).hexdigest()=='8f2d685a75b8c729689866c34d87da70f8aabef94294789108eb2cc8df5e8e24'
    assert initial=='1730970b62edb48827704a300a5a1e4c3fb02fdd'
    return training(t,w,tag),proof_files(base,addon,tag,rev,old)


def eligible(rev):
    for name in ('dense_build.py','seven_build.py','bend_build.py','bend_clock.py','test_bend_build.py'):
        pinned(name,rev)
    for f,s in [('BEND_PLAN_CN.md',PLAN),('StepwiseGrowplainS94U4000.json',CONTROL),
                ('StepwiseGrowplainS92U4000.json',PARENT)]:
        assert sha256(pinned(f,rev)).hexdigest()==s


def build(tag,k,rev,op):
    assert op in ('create','check')
    eligible(rev)
    train,proof=derive(tag,int(k),rev)
    name=f'bend116{tag}v1'
    return dict(tag=tag,base=112,rev=rev,origin=RELEASE,control=CONTROL,parent=PARENT,
                train=write(Path(name),train,op=='create'),audit=write(Path('audit'+name+'r1'),proof,op=='create'))


if __name__=='__main__':
    print(json.dumps(build(*sys.argv[1:]),sort_keys=True,indent=2))

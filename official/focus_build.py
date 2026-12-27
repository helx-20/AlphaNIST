"""Bind the live action predictor to the two independent branches of the preceding experiment."""
import ast
import json
from hashlib import sha256
from pathlib import Path
import sys
from action_build import make as previous,write,REPO
from focus_live import ARMS,LINEAR,ranking,BUNDLE
from reach_build import manifest
from sprint_gate import decision
from sprint_build import edit

PLAN='c5f1b87745e648e34c39a341a061afb67b0d85e5753f6c2b2c926f21893b727f'
EXTRA={
    "focus_live.py": "8a89ccf375cd577109ba1ca9d5bc36cfdb1456cdc18edb1540b66c4166307384",
    "sense_actor.py": "0683dee7a9745cf5aff3914b4ca3ce894b57b78b4a3cfb7034d9dbbfeb1969d9",
    "sensitivity_model.py": "03a8d8dcfd94aeb33a9942bbb6283ff25c271269cba0bbab3d2e1d32de2bfbd8",
    "sensitivity_read.py": "08cf79c34b3fbd4d1bdb51f1fedb1773a8fd380148b4df2b9102da327029dbf6"
}
LIVE=EXTRA['focus_live.py']


def make(repo,selected,tag):
    base='warnloss' if ARMS[tag][1] else 'warnbase'
    root=repo/'official'
    assert sha256((root/'FOCUS_TRAIN_CN.md').read_bytes()).hexdigest()==PLAN
    data,source=previous(repo,selected,base)
    assert source['age']==8 and source['limit']==40
    assert not source['shared'] and tag in ARMS and ARMS[tag][1]==source['bonus']
    for key,h in EXTRA.items():
        assert key not in data
        data[key]=(root/key).read_bytes()
        assert sha256(data[key]).hexdigest()==h
    edit(data,'renew_plan.py',(f"TAG='{base}'",f"TAG='{tag}'"))
    edit(data,'action_signal.py',("""ARMS={'warnbase':(False,False), 'warntail':(True,False),
      'warnloss':(False,True), 'warnpair':(True,True)}""","""from focus_live import ARMS"""))
    edit(data,'renew_rank.py',
         ('def score(rule,params,tables,x,value,age,weight):',
          'def score(rule,params,tables,x,value,age,weight,sense,mu,task):'),
         ("""    from action_signal import middle
    y=middle(p)""","""    from focus_live import score as priority
    from renew_plan import TAG
    y,s=priority(TAG,params['model'],sense,x,value,age,mu,task,p)
    pred=torch.stack((s,pred[:,1]),1)"""),
         ('        self.rule=rule',"""        from focus_live import read_model
        self.sense=read_model(device)
        self.rule=rule"""),
         ('def rank(self,alg,feature,obs,age,birth):','def rank(self,alg,feature,obs,age,birth,task):'),
         ("""        y,p,pred=score(self.rule,self.params,self.tables,feature,value,age,birth)
        return y,p,pred,value""","""        assert not alg.actor.is_recurrent
        mu=alg.actor(obs,stochastic_output=False).detach()
        y,p,pred=score(self.rule,self.params,self.tables,feature,value,age,birth,self.sense,mu,task)
        return y,p,pred,value,mu"""))
    edit(data,'commit_guard.py',
         (f"env.device,'{base}')",f"env.device,'{tag}')"),
         ('return paired.act(ticks,alg,normal_act,obs,cover.root,raw.episode_length_buf)',
          'return paired.act(ticks,alg,normal_act,obs,cover.root,raw.episode_length_buf,ranker,reset_info.sampled_cells%5)'),
         ("paired.signal.finish(obs,alg.storage,ranker.params['model'])",
          "paired.signal.finish(obs,alg.storage,ranker.params['model'])\n            paired.advice.apply(alg.storage.advantages)"),
         ('scores,static,pred,v=ranker.rank(alg,features,obs,age,birth)',
          'scores,static,pred,v,mu=ranker.rank(alg,features,obs,age,birth,task)'),
         ('target.tickets.panel(ticks,p,birth,features,age,static,pred,v)',
          'target.tickets.panel(ticks,p,birth,features,age,static,pred,v,mu,task)'))
    edit(data,'renew_split.py',
         ('age,prob,forecast,value):','age,prob,forecast,value,mu,task):'),
         ('p=prob,pred=forecast,weight=birth','p=prob,pred=forecast,weight=birth,mu=mu,task=task'))
    edit(data,'action_couple.py',
         ('        self.signal=Contrast(n,ticks,device,tag)',"""        from focus_live import Advice
        self.signal=Contrast(n,ticks,device,tag)
        self.advice=Advice(tag,n,ticks,device)"""),
         ('def act(self,tick,alg,call,obs,roots,age):','def act(self,tick,alg,call,obs,roots,age,ranker,task):'),
         ('        assert torch.equal(state(self.device),after)',"""        assert not self.signal.shared
        self.advice.observe(tick,ranker,obs,mu,tx.values.flatten(),age,task,eps)
        assert torch.equal(state(self.device),after)"""),
         ("        z['contrast']=self.signal.export()","""        z['contrast']=self.signal.export()
        z['advice']=self.advice.export()"""))
    new=manifest(data)
    assert set(data)==set(source['sha'])|set(EXTRA)
    assert {k for k,h in source['sha'].items() if new[k]!=h}=={
        'action_signal.py','renew_rank.py','commit_guard.py','renew_split.py','action_couple.py','renew_plan.py'}
    for k,v in data.items():
        if k.endswith('.py'):
            ast.parse(v,filename=k)
    return data,dict(source,tag=tag,plan=PLAN,source_plan=source['plan'],live=LIVE,bundle=BUNDLE,
                     linear=tag in LINEAR,ranking=ranking(tag),signal=new['action_signal.py'],
                     paired=new['action_couple.py'],sha=new)


def name(dest,age):
    tags=[tag for tag in ARMS if dest.name==f'renew{age}{tag}v1']
    assert len(tags)==1,dest
    return tags[0]


def seal(repo,dest,create):
    tag=name(dest,76)
    data,proof=make(repo,decision(repo/'official'),tag)
    write(dest,data,create)
    return proof


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(seal(REPO,Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))

"""Whole gradients, exact first minibatch variance and paired optimizer replays."""
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist

from freeze_rollout import make_score,batch
from whole_gradient import inspect,actor_grad
from renew_rank import Ranker,FIT,CENTER
from renew_split import allocate
from shuffle_rows import measure as row_norms
from shuffle_replay import replay


def positive(plan,counts,y,age,lineage):
    """Positive scores are a prefix. Keep the same prefix of the destination permutation."""
    num,vacant,wish,taken=counts
    active=(age>=32)&(age<=128)&(lineage==1)
    want=min(20,int((active&(y>0.)).sum()))
    n=min(want,vacant//2)
    assert want<=wish and n<=taken
    if n<taken:
        plan=type(plan)(plan.src[:n],plan.fan[:n],plan.owner[:n],plan.dst[:n],
                        plan.keep[:n],plan.sizes,plan.drop[:n])
    torch._assert_async((y[plan.src]>0.).all(),'nonpositive selection')
    return plan,(num,vacant,want,n)


class Trial:
    def __init__(self,rule,ranker):
        self.rule=rule
        self.ranker=ranker
        self.events={}
        self.active=[]
        self.scores=[]

    @torch.no_grad()
    def select(self,alg,obs,feature,age,lineage,birth,coin,local,task):
        assert self.rule!='control' and self.ranker is not None
        y,p,pred,_=self.ranker.rank(alg,feature,obs,age,birth)
        if self.rule=='price':
            y=(pred[:,0]*birth.double().square()-89.64052278119091*pred[:,1]).clamp_min(0.)
            torch._assert_async(torch.isfinite(y).all(),'invalid price')
        if local>=0:
            assert alg.storage.step==local and local not in self.events
        plan,counts=allocate(task,age,lineage,y,coin,20,restricted=True)
        if self.rule=='price':
            plan,counts=positive(plan,counts,y,age,lineage)
        if local>=0:
            s,d=plan.src,plan.dst
            self.events[local]=(s.clone(),d.clone(),birth[s].clone())
            # Keep the complete eligible set and its pre-choice scores for ranking checks.
            self.scores.append(dict(t=local,src=s.cpu(),dst=d.cpu(),choice=plan.drop.cpu(),
                                    lineage=lineage.cpu().clone(),age=age.cpu().clone(),weight=birth.cpu().clone(),
                                    task=task.cpu().clone(),prob=p.cpu(),prediction=pred.cpu(),score=y.cpu()))
        return plan,counts

    def frame(self,lineage,local):
        assert len(self.active)==local
        torch._assert_async(((lineage==1)|(lineage==.5)).all(),'invalid fork lineage')
        self.active.append((lineage==.5).sum())


def measure(runner,trial):
    from pool_clone import MixedClone
    from target_training import fingerprint
    from weighted_ppo import validate
    from more_plan import START,TABLE
    from grow_source import check_law,random_stamp
    assert trial.name=='growplain' and dist.get_world_size()==2 and trial.first==74
    rank=dist.get_rank()
    alg=runner.alg
    validate(alg)
    assert runner.current_learning_iteration==72001 and runner.env.clip_actions is None
    alg.train_mode()
    copier=MixedClone(runner.env.unwrapped)
    target=copier.acc.target_training
    check_law(trial.name,target.draw.p,target.draw.q,target.draw.ratio)
    risk=target.proposal['risk']
    net,timer=make_score(runner.env.device,target)
    path=Path(os.environ['NIST_TARGET_DIR'])
    rule=os.environ['FROZEN_ARM']
    begin=int(os.environ['FROZEN_BEGIN'])
    count=int(os.environ['FROZEN_COUNT'])
    warm=int(os.environ['FROZEN_WARM'])
    assert rule in ('control','head','price') and os.environ['FROZEN_SPARE']=='yes'
    assert warm==352 and (begin,count) in ((14910,2),(14000,64),(14064,64))
    assert os.environ['CYCLE_PIN']==CENTER and os.environ['FORK_PIN']==FIT
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0,1','2,3','4,5','6,7')
    pilot=begin==14910
    control=rule=='control'
    method='control' if control else 'fresh'
    ranker=None if control else Ranker('head',target.parent_model,runner.env.device)
    def state():
        return fingerprint([*alg.actor.state_dict().values(),*alg.critic.state_dict().values()])
    initial=state()
    print('FROZEN_START',rank,START,TABLE,risk,initial,rule,warm,count,begin,flush=True)
    for i in range(begin,begin+count):
        job=Trial(rule,ranker)
        entry,w,labels=batch(runner,method,i,net,timer,copier,warm,experiment=job)
        assert entry['arm']==method and list(labels)==['native']
        assert torch.equal(labels['native'],alg.storage.advantages.flatten())
        values,audit=inspect(alg.storage,job.events,w,job.active,control)
        assert [z[:2] for z in audit['cost'] if z[1]]==[z[:2] for z in entry['active']]
        assert sum(z[1] for z in audit['cost'])*2==audit['first_steps']
        gradient,raw=row_norms(alg,w,pilot)
        pilot_error=None
        if pilot:
            full,delta=actor_grad(alg,w,{'original':values['original']})
            diff=(gradient.double()-full['original'].double()).norm()
            pilot_error=float(diff/gradient.double().norm())
            assert delta==raw['gap'] and pilot_error<1.e-4,pilot_error
        moves,summary=replay(alg,w,i,rank,pilot)
        assert random_stamp(torch.device(runner.env.device))==entry['end']
        alg.storage.clear()
        assert state()==initial
        check=[fingerprint([v]) for v in moves]
        entry.update(actor=START,table=TABLE,risk=risk,nets=initial,rank=rank,replay_max=raw['gap'],
                     rule=rule,audit=audit,fit=FIT,center=CENTER,row=raw,oracle=pilot_error,move=check,
                     replay=summary,initial_gradient=fingerprint([gradient]))
        with (path/f'block-{i}-{rank}.json').open('x') as f:
            json.dump(entry,f,sort_keys=True,allow_nan=False)
        with (path/f'fork-{i}-{rank}.pt').open('xb') as f:
            torch.save(job.scores,f)
        if not rank:
            with (path/f'gradient-{i}.pt').open('xb') as f:
                torch.save(dict(original=gradient.cpu(),a=moves[0].cpu(),b=moves[1].cpu()),f)
        print('FROZEN_BLOCK',rank,i,entry['incoming'],entry['totals'],entry['copies'],raw['gap'],
              raw['error'],pilot_error,summary['repeat'],flush=True)
    dist.barrier()
    print('FROZEN_END',rank,rule,count,initial,flush=True)

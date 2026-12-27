"""Validate legacy/refit by minimum age with the same fresh continuing simulation."""
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from cycle_expand import denominator,POLICY
from cycle_rollout import DIM
from fork_head import load_frozen
from freeze_rollout import make_score
from refit_order import RefitOrder,NAMES
from refit_credit import RefitScores
from refit_head import scores,load_refit,OLD,PRICE
from stream_order import FULL,PENALTY
from stream_run import block
from state_risk import digest
from target_training import fingerprint

MODEL='963cd61807e8b127db8cb97ae65e4ce056afeaadab942fdc6bb02a918a11b0fd'
CENTER='786c75554baa06d8b445405fcbdae2b38554f118d899959ffdccd5a407701f13'
HOLD='af1cb8d498a5b4f7562801c7bb58dab18729fc837115b9a8af36cae0996a7edc'
PIN='9c55b6ca729859b10dc0597165796f34fd5cbe1611cee9216b5f6c353f2103be'


def decide(alg,obs,head,rule,t,age,w,audit,*,rescore=None,capture=False):
    cloud=obs['perception'].reshape(FULL,768,3)[:,::16].flatten(1)
    x=torch.cat((obs['policy'],cloud),1)
    assert x.shape==(FULL,294) and not alg.critic.is_recurrent
    value=alg.critic(obs).flatten()
    assert torch.isfinite(value).all()
    snapshot={}
    if capture:
        from stream_order import CLOCK
        from failure_capture import observed_scores
        pred,z=observed_scores(*head,x,value,age,w,observe=snapshot if t in CLOCK else None)
    else:
        pred,z=scores(*head,x,value,age,w)
    if rescore is not None:
        z=rescore(pred,w,z)
    pick=rule.choose(t,age,z)
    record=dict(t=t,src=pick.source.cpu(),dst=pick.destination.cpu(),
                use=pick.membership.cpu(),ages=pick.ages.cpu(),fresh=pick.fresh,k=pick.k,
                taken=pick.taken,pred=pred.cpu(),scores=z.cpu(),**rule.diag)
    if audit:
        record.update(x=x.cpu(),value=value.cpu())
    elif getattr(rule,'save_values',False):
        record['value']=value.cpu()
    record.update(snapshot)
    return pick,record


def measure(runner,trial,*,capacity=False,transport=False,pace=False,cut=False,mirror=False,loan=False,boundary=False,control=False,future=False,focus=False):
    from pool_clone import MixedClone
    from weighted_ppo import validate
    from more_plan import START,TABLE
    from grow_source import check_law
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
    device=runner.env.device
    net,_=make_score(device,target)
    path=Path(os.environ['NIST_TARGET_DIR'])
    start=int(os.environ['FROZEN_BEGIN'])
    blocks=int(os.environ['FROZEN_COUNT'])
    assert os.environ['FROZEN_ARM']=='judge' and PRICE==PENALTY
    assert not (transport or pace) or capacity
    assert not (transport and pace)
    assert not cut or transport
    assert not boundary or (transport and not cut and not mirror and not pace and not loan)
    assert not mirror or (capacity and not pace)
    assert not loan or (capacity and not transport and not pace and not mirror)
    assert not focus or loan
    assert not future or control
    assert not control or (transport and not any([boundary,cut,mirror,pace,loan]))
    schedule={}
    decider=decide
    account=RefitScores
    if capacity:
        from functools import partial
        from capacity_order import bind,parameters,CapacityOrder,FORMAL,PILOT,NAMES as labels
        if transport:
            from proposal_draw import install,FORMAL,PILOT
            if cut:
                from cut_draw import install,FORMAL,PILOT
                from cut_scores import CutScores as account
            schedule=dict(full_backward=True)
            if future:
                from future_credit import FORMAL,PILOT,configure
            elif control:
                from control_credit import FORMAL,PILOT,configure
            if boundary:
                from boundary_order import BoundaryOrder as CapacityOrder,FORMAL,PILOT,NAMES as labels,CHECK,CLOCK,REFERENCE
                from boundary_scores import BoundaryScores as account
                schedule.update(checks=CHECK,clock=CLOCK,reference_count=REFERENCE)
        if mirror:
            from mirror_order import MirrorOrder as CapacityOrder,FORMAL,PILOT,NAMES as labels
            from mirror_scores import MirrorScores as account
            from mirror_noise import MirrorNoise
            if transport:
                from mirror_tables import blocks_for
                FORMAL,PILOT=blocks_for(cut)
            schedule=dict(full_backward=True,noise_factory=MirrorNoise)
            if transport:
                from failure_capture import observe
                account,schedule['noise_factory']=observe()
                decider=partial(decide,capture=True)
        if loan:
            from twin_credit import TwinScores as account
            from loan_order import LoanOrder as CapacityOrder,FORMAL,PILOT,NAMES as labels,CHECK,CLOCK,new_count,REFERENCE
            schedule=dict(checks=CHECK,clock=CLOCK,full_backward=True,reference_count=REFERENCE)
        if focus:
            from variance_order import VarianceOrder as CapacityOrder,FORMAL,PILOT,NAMES as labels,CHECK,CLOCK
            from variance_tape import VarianceScores as account,export
            from focus_live import read_model
            from stream_order import REF
            from variance_order import decide as focus_decide
            decider=partial(focus_decide,sensor=read_model(device),acc=copier.acc)
            schedule=dict(checks=CHECK,clock=CLOCK,full_backward=True,reference_count=REF)
        if pace:
            from pace_order import PaceOrder as CapacityOrder,FORMAL,PILOT,NAMES as labels,CHECK,CLOCK,new_count
            schedule=dict(checks=CHECK,clock=CLOCK)
        assert (start,blocks) in [(PILOT,4)]+[(a,96) for _,a in FORMAL]
        decision=os.environ['CAP_PARENT']
        name=bind(os.environ['CAP_FILE'],decision)
        select=partial(CapacityOrder,source=name)
        _,early=parameters(name)
        audit=start==PILOT
        if transport:
            assert name=='new8' and early==8
            receipt=install(target.draw,os.environ['LAW_FILE'],os.environ['LAW_PIN'],START,TABLE,decision)
    else:
        assert (start,blocks) in ((13910,4),(13100,96),(13196,96),(13292,96))
        decision,select,labels,early,audit=MODEL,RefitOrder,NAMES,8,start==13910
    assert os.environ['FORK_PIN']==OLD and os.environ['CYCLE_PIN']==PIN
    assert digest(Path(os.environ['CYCLE_FILE']))==PIN
    old=load_frozen(os.environ['FORK_FILE'],OLD,device)
    new=load_refit(os.environ['REFIT_FILE'],MODEL,old,device)
    assert new['holdout']==HOLD
    if control:
        account=configure(start,old['model'],device,decision,receipt)
    get_state=lambda:fingerprint([*alg.actor.state_dict().values(),*alg.critic.state_dict().values()])
    initial=get_state()
    assert (old['actor'],old['law'],old['risk'],old['nets'],old['pin'])==(START,TABLE,risk,initial,PIN)
    assert tuple(old['model'])==tuple(net.state_dict())
    assert all(torch.equal(a,old['model'][k]) for k,a in net.state_dict().items())
    p=Path(os.environ['STREAM_CENTER'])
    assert digest(p)==os.environ['STREAM_PIN']==CENTER
    z=torch.load(p,map_location=device,weights_only=True)
    assert digest(p)==CENTER and (z['actor'],z['table'],z['risk'],z['nets'],z['head'],z['pin'])==(
            START,TABLE,risk,initial,OLD,PIN)
    assert z['indices']==list(range(12000,12016))
    centers=z['centers']
    assert len(centers)==2
    assert all(t.shape==(DIM,) and t.dtype==torch.double and t.isfinite().all() for t in centers)
    scale=denominator(os.environ['NIST_CONTINUE'],alg.actor,device)
    assert scale[1]==POLICY
    print('FROZEN_START',rank,START,TABLE,risk,initial,'judge',blocks,start,PIN,CENTER,MODEL,flush=True)
    for i in range(start,start+blocks):
        entry,extras=block(runner,copier,i,(old,new),centers,scale,audit,early,
                           (select,account,decider),**schedule)
        assert get_state()==initial and entry['arms']==list(labels)
        entry.update(center=CENTER,head=OLD,actor=START,table=TABLE,risk=risk,nets=initial,
                     arm='judge',calibration=PIN,decision=decision)
        if capacity:
            entry.update(source=name,refit=MODEL)
            if transport:
                entry['proposal']=receipt
            if pace or loan:
                entry['focus']=new_count(extras)
                assert 0<entry['focus']<=entry['births']
        if focus:
            entry.update(export(path,i,rank,extras))
        pack=path/f'fit-{i}-{rank}.pt'
        with pack.open('xb') as f:
            torch.save(extras,f)
        entry['file']=digest(pack)
        with (path/f'block-{i}-{rank}.json').open('x') as f:
            json.dump(entry,f,sort_keys=True,allow_nan=False)
        print('FROZEN_BLOCK',rank,i,entry['counts'],entry['early'],entry['union'],
              max((x['full_relative'] for x in entry['proof']),default=0),
              round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('FROZEN_END',rank,'judge',blocks,initial,flush=True)

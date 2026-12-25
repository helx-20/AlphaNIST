"""Measure transported heads without updating any policy, encoder or optimizer state."""
from functools import partial
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist

from cycle_expand import denominator
from cycle_rollout import DIM
from drift_order import (IDENTITY,ACTOR,NETS,LAW,RISK,ENCODER,TRAINING,LR,STEP,PARENT,NAMES,
                         CHECK,FIT,QUOTE,PILOT,FORMAL,SAME,check_precision,prices,rescore,DriftOrder)
from fork_head import load_frozen
from freeze_rollout import make_score
from refit_credit import RefitScores
from refit_head import load_refit,OLD
from refit_run import PIN,MODEL,HOLD,decide
from stream_run import block
from state_risk import digest
from target_training import fingerprint


def measure(runner,trial):
    from pool_clone import MixedClone
    from weighted_ppo import validate
    import more_plan as parent
    from grow_source import check_law
    assert digest(Path(parent.__file__).with_name('reach.json'))==PARENT
    assert (parent.START,parent.TABLE,parent.LR,parent.RECEIPT['steps'])==(ACTOR,LAW,LR,STEP)
    assert trial.name=='growplain' and dist.get_world_size()==2 and trial.first==78
    rank=dist.get_rank()
    alg=runner.alg
    validate(alg)
    assert runner.current_learning_iteration==80001 and runner.env.clip_actions is None
    alg.train_mode()
    full_backward=False
    precision=check_precision(full_backward)
    copier=MixedClone(runner.env.unwrapped)
    target=copier.acc.target_training
    check_law(trial.name,target.draw.p,target.draw.q,target.draw.ratio)
    device=runner.env.device
    assert target.proposal['risk']==RISK and target.proposal['model']==ENCODER
    make_score(device,target)  # verifies the actual 80k network loaded by the opening sampler
    path=Path(os.environ['NIST_TARGET_DIR'])
    code=digest(path.parents[3]/'freeze.sha')
    assert code==os.environ['DRIFT_CODE']
    mode=os.environ['FROZEN_ARM']
    start=int(os.environ['FROZEN_BEGIN'])
    blocks=int(os.environ['FROZEN_COUNT'])
    judge=mode=='judge'
    assert mode in ('calibrate','judge')
    assert (start,blocks) in ([(QUOTE,32),(PILOT,4)]+[(a,96) for _,a in FORMAL] if judge else [(CHECK,1),(FIT,16)])
    assert os.environ['FORK_PIN']==OLD and os.environ['CYCLE_PIN']==PIN
    assert digest(Path(os.environ['CYCLE_FILE']))==PIN
    old=load_frozen(os.environ['FORK_FILE'],OLD,device)
    new=load_refit(os.environ['REFIT_FILE'],MODEL,old,device)
    assert tuple(old[k] for k in ('actor','nets','law','risk'))==TRAINING
    assert old['pin']==PIN and new['holdout']==HOLD
    get_state=lambda:fingerprint([*alg.actor.state_dict().values(),*alg.critic.state_dict().values()])
    assert get_state()==NETS and all(t!=u for t,u in zip(IDENTITY,TRAINING,strict=True))
    h=centers=scale=rates=components=None
    proof=os.environ['DRIFT_DECISION']
    if not judge or start==QUOTE:
        assert proof=='0'*64
    if judge:
        p=Path(os.environ['STREAM_CENTER'])
        h=os.environ['STREAM_PIN']
        assert digest(p)==h
        z=torch.load(p,map_location=device,weights_only=True)
        assert digest(p)==h and tuple(z[k] for k in ('actor','nets','table','risk'))==IDENTITY
        assert (z['code'],z['head'],z['pin'],z['precision'])==(code,OLD,PIN,precision)
        assert z['indices']==list(range(FIT,FIT+16))
        centers=z['centers']
        assert len(centers)==2
        assert all(t.shape==(DIM,) and t.dtype==torch.double and t.isfinite().all() for t in centers)
        scale=denominator(os.environ['NIST_CONTINUE'],alg.actor,device,policy=ACTOR,lr=LR,step=STEP)
        assert scale[1]==ACTOR
        rates=SAME if start==QUOTE else prices(os.environ['DRIFT_FILE'],proof,h,code)
        components=(DriftOrder,RefitScores,partial(decide,rescore=partial(rescore,rates=rates)))
    print('FROZEN_START',rank,ACTOR,LAW,RISK,NETS,mode,blocks,start,PIN,h,MODEL,rates,precision,flush=True)
    for i in range(start,start+blocks):
        assert check_precision(full_backward)==precision
        entry,extra=block(runner,copier,i,(old,new),centers,scale,start==PILOT,8 if judge else 0,
                          components,policy_digest=ACTOR,full_backward=full_backward)
        assert check_precision(full_backward)==precision and get_state()==NETS
        if judge:
            assert entry['arms']==list(NAMES)
            if start==QUOTE:
                assert all(torch.equal(r['use'][:,1:],r['use'][:,1:2].expand(-1,3)) for r in extra['panels'])
        entry.update(center=h,head=OLD,actor=ACTOR,table=LAW,risk=RISK,nets=NETS,arm=mode,
                     calibration=PIN,decision=proof,refit=MODEL,rates=rates,precision=precision,parent=PARENT,code=code)
        pack=path/f'fit-{i}-{rank}.pt'
        with pack.open('xb') as f:
            torch.save(extra,f)
        entry['file']=digest(pack)
        with (path/f'block-{i}-{rank}.json').open('x') as f:
            json.dump(entry,f,sort_keys=True,allow_nan=False)
        print('FROZEN_BLOCK',rank,i,entry.get('counts',[]),entry['early'],entry['union'],
              max((x['full_relative'] for x in entry['proof']),default=0),
              round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('FROZEN_END',rank,mode,blocks,NETS,flush=True)

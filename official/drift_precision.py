"""Replay both safety networks at the simulator's batch size and precision settings."""
from pathlib import Path
import os
import sys
import torch

from cause_risk import network
from drift_plan import ROUNDS,LANES
from drift_source import bindings
from state_risk import load,digest

TOL=2.e-4


def inputs(d):
    saved=d['states']
    cloud=saved['obs_perception'].reshape(-1,768,3)[:,::16].flatten(1)
    x=torch.cat((saved['obs_policy'],cloud),1)
    r,l=d['tickets'][:,[1,3]].long().T
    assert x.shape==(len(r),294) and x.dtype==torch.float32 and torch.isfinite(x).all()
    return x,r,l


def compare(actual,repeat,cpu,full):
    """Preserve the original cross-precision diagnostic even if it missed tolerance."""
    for a in (actual,repeat,cpu,full):
        assert a.dtype==torch.float32 and a.shape==actual.shape and a.shape[1:]==(2,)
        assert ((a>=0)&(a<=1)).all()
    def diff(a,b):
        x=(a-b).abs()
        return dict(max_abs=x.amax(0).tolist(),mean_abs=x.double().mean(0).tolist(),
                    at_least_2e_4=(x>=TOL).sum(0).tolist(),changed=(x!=0).sum(0).tolist())
    original=diff(actual,cpu)
    matched=diff(actual,repeat)
    full_precision=diff(cpu,full)
    assert max(matched['max_abs'])<1.e-6,matched
    assert max(full_precision['max_abs'])<TOL,full_precision
    return dict(original_cpu_vs_simulator=original,
                original_passed=max(original['max_abs'])<TOL,
                simulator_vs_matched_gpu=matched,cpu_vs_full_gpu=full_precision,
                gpu_tf32_vs_full=diff(repeat,full))


@torch.inference_mode()
def cpu_scores(d,parent,weights):
    summary=load(parent)['summary']
    x,r,l=inputs(d)
    results=[]
    for w in weights:
        net=network(w,summary)
        results.append(torch.cat([net(batch).softmax(1)[:,1] for batch in x.split(2048)]))
    return torch.stack(results,1),d['scores'][r,l]


@torch.inference_mode()
def repeat_frames(nets,x,r,l,device,rounds=ROUNDS,lanes=LANES):
    # Networks have only row-local layers. Restore each selected row at its own
    # lane, zero-fill unused lanes, and keep the original matrix dimensions.
    assert ((r>=0)&(r<rounds)&(l>=0)&(l<lanes)).all()
    assert (r.diff()>=0).all()
    out=[]
    for obs,ids in zip(x.split(torch.bincount(r,minlength=rounds).tolist()),
                       l.split(torch.bincount(r,minlength=rounds).tolist()),strict=True):
        if not len(ids):
            continue
        batch=x.new_zeros((lanes,x.shape[1]))
        batch[ids]=obs
        assert torch.equal(batch[ids],obs)
        batch=batch.to(device)
        y=torch.stack([net(batch).softmax(1)[:,1] for net in nets],1)
        out.append(y.cpu()[ids])
    return torch.cat(out)


def distinct_frames(tickets):
    r,l=tickets[:,[1,3]].long().T
    assert ((r>=0)&(r<ROUNDS)&(l>=0)&(l<LANES)).all()
    key=r*LANES+l
    order=key.argsort(stable=True)
    first=torch.cat((torch.tensor([True]),key[order].diff()!=0))
    return order[first]


def audit(d,record,source,parent,weights):
    assert d['cfg']==record['cfg'] and record['source']==digest(source)
    assert record['n']==LANES and record['rounds']==ROUNDS and record['device']=='2'
    cpu,actual=cpu_scores(d,parent,weights)
    z=compare(actual,record['matched'],cpu,record['full'])
    assert z==record['comparison']
    idx=distinct_frames(d['tickets'])
    per_frame=compare(actual[idx],record['matched'][idx],cpu[idx],record['full'][idx])
    return dict(tickets=len(actual),unique_frames=len(idx),unique_comparison=per_frame,
                lanes=LANES,hardware=record['hardware'],
                torch=record['torch'],**z)


@torch.inference_mode()
def run(root,it):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='2' and torch.cuda.device_count()==1
    cfg,_,_,parent,weights=bindings(root,it)
    folder=root/'balanced20'/f'drift{it}'
    src=folder/'sources.pt'
    dest=folder/'precision.pt'
    d=load(src)
    assert d['cfg']==cfg and not dest.exists()
    x,r,l=inputs(d)
    cpu,actual=cpu_scores(d,parent,weights)
    reference=load(parent)['summary']
    models=[network(w,reference,'cuda') for w in weights]
    results=[]
    # The same flags as train_rsl_rl.run, then full-precision matrix inputs.
    for enabled in (True,False):
        torch.backends.cuda.matmul.allow_tf32=enabled
        torch.backends.cudnn.allow_tf32=enabled
        torch.backends.cudnn.deterministic=False
        torch.backends.cudnn.benchmark=True
        assert torch.backends.cuda.matmul.allow_tf32==enabled
        results.append(repeat_frames(models,x,r,l,'cuda'))
    z=compare(actual,results[0],cpu,results[1])
    report=dict(cfg=cfg,source=digest(src),matched=results[0],full=results[1],
                device=os.environ['CUDA_VISIBLE_DEVICES'],n=LANES,rounds=ROUNDS,
                hardware=torch.cuda.get_device_name(0),torch=str(torch.__version__),comparison=z)
    with dest.open('xb') as f:
        torch.save(report,f)
    print('PRECISION_OK',it,digest(dest),z,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]))

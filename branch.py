"""Collect paired action interventions exclusively from the nominal training bank."""
import sys
import numpy as np
import torch
from frozen_rollout import (BASE, ROOT, TASKS, TorchPolicy, digest, verify, compact,
                            env_config, BatchedAssemblyEnv)

FIELDS=("state","prev_action","grip_cmd","hist","t","task")
K=8


def choose_rows(out,family,rng):
    rows=[]
    for f in range(5):
        bad=np.flatnonzero((family==f)&(out[:,0]==0))
        good=np.flatnonzero((family==f)&(out[:,0]==1))
        rows.extend(bad)
        rows.extend(rng.choice(good,len(bad),replace=False))
    return np.array(rows,dtype=int)


def observe(policy,env):
    ob=env.observe()
    def tensor(k):
        return torch.as_tensor(ob[k],dtype=torch.float32)
    pts=policy.pts(policy.remap[ob["task"]],tensor("tcp_p"),tensor("tcp_R"),
                   tensor("part_p"),tensor("part_q"),tensor("finger"))
    prop=tensor("proprio")
    return torch.cat([pts,prop],1),policy.model.dist(pts,prop)


def snapshots(env,bank,rows,x,lookup,out):
    """Replay the recorded raw commands, checking every original terminal outcome."""
    env.set_states(np.arange(len(rows)),bank["states"][rows])
    copies={k:[] for k in FIELDS}
    selected=[]
    for t in range(env.horizon):
        ids=lookup[rows,t]
        assert (ids>=0).all()
        remaining=out[rows,3]-t
        keep=np.isin(remaining,[1,2,5,12,25])|(t==1)
        if keep.any():
            selected.extend(rows[keep])
            for k in FIELDS:
                copies[k].append(getattr(env,k)[keep].copy())
        _,done,info=env.step(x[ids,-8:])
        assert np.array_equal(done,remaining==1)
        for j,key in enumerate(("success","safety","timeout")):
            assert np.array_equal(info[key][done],out[rows[done],j])
        rows=rows[~done]
        if not len(rows):
            break
        compact(env,~done)
    assert not len(rows)
    for k in FIELDS:
        setattr(env,k,np.repeat(np.concatenate(copies[k]),K,axis=0))
    env.N=len(selected)*K
    return np.array(selected)


@torch.inference_mode()
def collect(task):
    assert str(ROOT)=="frozen317"
    verify(BASE)
    j=TASKS.index(task)
    name=task+"_train.npz"
    dest=ROOT/"branches"/name
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        return
    src=ROOT/"steps"/name
    z=np.load(src)
    bank=ROOT/"banks"/name
    assert z["model"]==digest(BASE) and z["bank"]==digest(bank)
    data=np.load(bank)
    x,out=z["x"],z["outcomes"]
    rows=choose_rows(out,data["family"],np.random.default_rng(31280+j))
    if not len(rows):
        print(task,"no training failures")
        return
    policy=TorchPolicy(BASE,[task])
    env=BatchedAssemblyEnv([task],np.zeros(len(rows),int),env_config(policy.args,4))
    lookup=np.full((len(out),env.horizon),-1,int)
    lookup[z["episode"],z["step"]]=np.arange(len(x))
    try:
        parent=snapshots(env,data,rows,x,lookup,out)
        tick=env.t[::K].copy()
        n=len(parent)
        gen=torch.Generator().manual_seed(91730+j)
        index=np.arange(n*K)
        labels=np.zeros((n*K,4),dtype=np.int32)
        for offset in range(env.horizon):
            obs,dist=observe(policy,env)
            if offset==0:
                np.testing.assert_allclose(obs[::K].numpy(),x[lookup[parent,tick],:-8],atol=1e-5,rtol=1e-5)
                assert torch.equal(obs,obs[::K].repeat_interleave(K,0))
                noise=torch.randn((n*K,8),generator=gen)
            else:
                noise=torch.randn((n,8),generator=gen)[index//K]
            action=dist.mean+noise*dist.stddev
            if offset==0:
                features=torch.cat((obs,action),1).numpy().reshape(n,K,-1)
            _,done,info=env.step(action.numpy())
            if done.any():
                labels[index[done],:3]=np.stack([info[k][done] for k in ("success","safety","timeout")],1)
                labels[index[done],3]=offset+1
                index=index[~done]
                if not len(index):
                    break
                compact(env,~done)
        assert not len(index) and (labels[:,:3].sum(1)==1).all()
        labels=labels.reshape(n,K,4)
        assert (labels[:,:,3]+tick[:,None]<=env.horizon).all()
        tmp=dest.with_suffix(".tmp.npz")
        np.savez(tmp,x=features,outcomes=labels,parent=parent,tick=tick,prior=out[parent],
                 source=digest(src),model=digest(BASE))
        tmp.replace(dest)
        print(task,n,int((np.ptp(labels[:,:,0],axis=1)>0).sum()),flush=True)
    finally:
        env.close()


if __name__=="__main__":
    collect(sys.argv[1])

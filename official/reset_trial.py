"""Fixed bank proposals. Probabilities are conditional on the assigned task."""
from pathlib import Path
import torch
from capture import check_disjoint
from reset_yield import proposal
from state_risk import load, digest, Risk

MODES=('uniform','beta3','top10_mix')


def distributions(cells, scores):
    result={}
    for mode in MODES:
        q=torch.zeros(len(cells),dtype=torch.float64)
        for task in range(5):
            mask=cells%5==task
            q[mask]=proposal(scores[mask].double(),mode)
            assert abs(q[mask].sum()-1)<1e-8
        assert torch.isfinite(q).all() and (q>0).all()
        result[mode]=q
    return result


def draw_reset(cells, q, seed, width):
    g=torch.Generator().manual_seed(seed)
    slots=[]
    for task in range(5):
        ids=torch.where(cells%5==task)[0]
        u=torch.rand(width,generator=g,dtype=torch.float64)
        cdf=q[ids].cumsum(0)
        cdf[-1]=1.
        slots.append(ids[torch.searchsorted(cdf,u,right=True)])
    return torch.cat(slots)


def prepare(env, acc, frozen, model, prefix, n):
    prefix=Path(prefix)
    root=prefix.parent.parent
    for path in [root/'eval7341/five7341.pt',root/'validation8741/bank.pt']+[
            prefix.with_name(prefix.name+'-'+k)/'bank.pt' for k in ('train','valid','diag')]:
        check_disjoint(frozen,load(path))
    checkpoint=load(prefix.with_suffix('.pt'))
    assert checkpoint['summary']['sha']==digest(model)
    net=Risk().to(env.device)
    net.load_state_dict(checkpoint['model'])
    net.eval()
    cells=frozen['cells'].cpu()
    reset=acc._sampler.reset
    parts=[]
    # Score each stored initial state once without advancing the physics.
    for ids in torch.arange(len(cells),device=env.device).split(n):
        slots=ids[torch.arange(n,device=env.device)%len(ids)]
        def force(*args,**kw):
            return reset(*args,state_ids=slots,**kw)
        acc._sampler.reset=force
        try:
            env.reset()
        finally:
            acc._sampler.reset=reset
        assert torch.equal(acc.sampled_slots,slots)
        obs=env.get_observations()
        cloud=obs['perception'].reshape(n,768,3)[:,::16].flatten(1)
        x=torch.cat([obs['policy'],cloud],1)
        parts.append(net(x[:len(ids)]).softmax(1)[:,1].cpu())
    scores=torch.cat(parts)
    assert len(scores)==len(cells)
    return dict(cells=cells.tolist(),scores=scores.tolist(),risk_sha=digest(prefix.with_suffix('.pt'))),distributions(cells,scores)

"""Measure a frozen actor on the training catalog. Force readings are never policy inputs."""
from pathlib import Path
import os
import hashlib
import torch
from phase_probe import (BASE,BANK,digest,program,STREAMS,KEYS,EVAL,GUARD,FIVE,VIEW,INIT,LANES,BLOCK,coefficients)

DESIGN='3fca2bf037f9d31ba5328441543fde912190827b47fc0864b8d3684118eae8c2'
RECORDER='01025c4a8bdd6c18f276e165774b281fb8a45b33ace4e4c24019deaf69b9d518'
POLICY='432e78b55fa1f98ca400d163e415b7fe615480c8cdd3943e0e5dec9771fd8914'
PATH='transport50/review/seven100stepwise/100000/growplain_five_4096_0/model_100000.pt'
T=350


def schedule(cells,phase):
    assert phase in ('pilot','formal') and len(cells)==262144 and not cells.is_cuda
    n=2 if phase=='pilot' else 96
    idx=1253031 if phase=='pilot' else 1253049
    g=torch.Generator(device='cpu').manual_seed(idx)
    task=torch.arange(LANES)//BLOCK
    plans=[]
    for k in range(5):
        src=torch.where(cells%5==k)[0]
        ids=src[torch.randperm(len(src),generator=g)]
        plans.append(ids[:BLOCK*n].view(n,BLOCK))
    result=torch.cat(plans,1)
    assert result.unique().numel()==n*LANES
    assert torch.equal((cells[result]%5).long(),task[None,:].expand(n,LANES))
    return result,idx*1000


def capture(env,raw,actor,meter,draw):
    from guard import execute,limits
    import five
    obs=env.get_observations()
    cloud=obs['perception'].reshape(LANES,768,3)[:,::16].flatten(1)
    x=torch.cat((obs['policy'],cloud),1).cpu()
    assert x.shape==(LANES,294) and x.dtype==torch.float32 and torch.isfinite(x).all()
    cap=limits(env.device,.9)
    g=torch.Generator(device=env.device).manual_seed(draw)
    eps=torch.randn((T,LANES,8),device=env.device,generator=g)
    final=[]
    rates=five.rates
    def read(f,task,failed):
        v=rates(f,task,failed)
        s=raw.scene.sensors['assembly_contact'].data.force_matrix_w.torch
        final.append(torch.linalg.vector_norm(s,dim=-1).flatten(1).amax(1))
        return v
    flags=[]
    five.rates=read
    try:
        for i in range(T):
            actor(obs,stochastic_output=True)
            loc,sd=actor.output_mean,actor.output_std
            if i==0:
                sig=sd[:1].clone()
                assert (sig>0).all()
            torch._assert_async((sd==sig).all(),'scale')
            a=execute(loc+eps[i]*sd,cap)
            if i==0:
                first=(loc.clone(),sig.clone(),eps[i].clone(),a.clone(),cap.clone())
            meter.start()
            obs,_,done,_=env.step(a)
            meter.end()
            f=torch.stack([raw.termination_manager.get_term(k) for k in KEYS],1).bool()
            torch._assert_async((done.bool()==f.any(1)).all(),'flags')
            flags.append(f)
    finally:
        five.rates=rates
    assert len(final)==len(meter.samples)==len(meter.ns)==T
    counters=torch.cat(meter.ns).cpu()
    assert counters.shape==(T,) and (counters==32).all()
    mask=torch.stack(flags,1)
    assert not mask[:,:,0].any() and mask.any(-1).any(1).all()
    end=mask.any(-1).int().argmax(1)
    y=mask[torch.arange(LANES,device=mask.device),end]
    assert torch.equal(y[:,5],end==T-1)
    live=torch.arange(T,device=end.device)[None,:]<=end[:,None]
    p=torch.stack(meter.samples,1)[live].contiguous().cpu()
    last=torch.stack(final,1)[live].contiguous().cpu()
    meter.samples.clear()
    meter.ns.clear()
    assert p.shape==(int(live.sum()),32) and torch.isfinite(p).all()
    assert torch.allclose(p[:,-1],last,atol=.002,rtol=2.e-5)
    assert torch.equal(p[:,-1]>50,last>50)
    assert torch.equal(y[:,2].cpu(),last[(end+1).cpu().cumsum(0)-1]>50)
    assert int((last>50).sum())==int(y[:,2].sum())
    return dict(draw=draw,x=x,y=y.cpu(),length=(end+1).cpu(),samples=p,final=last,
                first=[a.cpu() for a in first],counters=counters,
                noise=hashlib.sha256(eps.cpu().numpy().tobytes()).hexdigest())


def run(self,torch,TASKS,bank,output,seed):
    from phase_view import Meter
    env=self.env
    raw=env.unwrapped
    assert raw.num_envs==LANES and int(env.max_episode_length)==T and seed==STREAMS[0]
    variant=raw.event_manager.get_term_cfg('assembly_variants').func
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    assert acc.state_data.shape==(INIT,72) and acc.state_cell_indices.shape==(INIT,)
    info=dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets)
    b=torch.load(bank,weights_only=True,map_location='cpu')
    assert info==b['info'] and info['tasks']==list(TASKS)
    desired=torch.tensor([variant.variant_names.index(t) for t in TASKS],device=env.device).repeat_interleave(BLOCK)
    model=bank.parents[2]/PATH
    assert digest(model)==POLICY
    actor=self.alg.actor
    actor.load_state_dict(torch.load(model,map_location=env.device,weights_only=False)['actor_state_dict'])
    actor.eval()
    phase=os.environ['MECH_PHASE']
    plans,first=schedule(b['cells'],phase)
    reset=acc._sampler.reset
    ids=torch.arange(LANES,device=env.device)
    def force(*args,**kw):
        return reset(*args,state_ids=ids,**kw)
    # Unobserved post-terminal activity uses only training states as well.
    acc.state_data.copy_(b['state'][:INIT])
    acc.state_cell_indices.copy_(b['cells'][:INIT])
    rows=[]
    for j,src in enumerate(plans):
        s=b['state'][src].to(env.device)
        cells=b['cells'][src].to(env.device)
        acc.state_data[:LANES].copy_(s)
        acc.state_cell_indices[:LANES].copy_(cells)
        acc._sampler.reset=force
        try:
            env.reset()
        finally:
            acc._sampler.reset=reset
        assert torch.equal(acc.sampled_slots,ids) and torch.equal(acc.state_data[ids],s)
        assert torch.equal(variant.variant_ids.long(),desired)
        assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
        q=raw.scene['robot'].data.joint_pos.torch.clone()
        assert torch.equal(q,s[:,13:22])
        mu=coefficients(raw)
        if not j:
            meter=Meter(raw)
        torch.manual_seed(first+100000+j)
        v=capture(env,raw,actor,meter,first+j)
        assert torch.equal(mu,coefficients(raw))
        v.update(slots=src,cells=cells.cpu(),q=q.cpu(),friction=mu)
        rows.append(v)
        print('PEAK_BATCH',j,v['draw'],len(v['samples']),v['y'].sum(0).tolist(),flush=True)
    d=dict(model=POLICY,collector=digest(Path(__file__)),bank=BANK,meter=meter.meta,
           phase=phase,plan=DESIGN,view=VIEW,ticks=T,flags=list(KEYS),rows=rows)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(rows),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='peak125'
    assert out.name.startswith(os.environ['MECH_PHASE']) and out.suffix=='.pt' and not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    base=BASE/'evaluate.py'
    assert digest(base)==EVAL and digest(BASE/'five.py')==FIVE
    assert digest(BASE/'guard.py')==GUARD and digest(BASE/'phase_view.py')==VIEW
    assert digest(BASE/'phase_probe.py')==RECORDER and digest(BASE/'PEAK_LABEL_PLAN_CN.md')==DESIGN
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

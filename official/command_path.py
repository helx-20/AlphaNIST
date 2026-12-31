"""Isolated command replay through each matched first episode. Never feeds a policy update."""
from pathlib import Path
import os,re,hashlib
from clock_path import (MODEL,BASE,KEY,KEYS,COLS,AUX,INITIAL,BLOCK,LANES,INIT,STREAMS,
                        ENGINE,BANK,digest,bank_rows,coefficients,MU,code_for,timings,
                        PINS as REF_PINS,configure,backend,GPU)
ORIGINAL='837f9a03b90181a8021b3db5f05ba5de0437aaabe00b44675e384daef71518c2'
PINS={**REF_PINS,'clock_path.py':ORIGINAL,'COMMAND_PLAN_CN.md':'1629c1cdf6701be583531699fd42ac0895707d39f8ed17e0543afca32cd949e6'}


def args(output):
    m=re.fullmatch(r'(f[0-4])([co])([12])([a-z])\.pt',output.name)
    assert m is not None and output.parent.name=='case120cmd'
    return m.groups()


from follow_replay import Observer


def schedule(reference,count,device):
    import torch
    length=reference['length']
    assert length.ndim==1 and 1<=length.min()<=length.max()<=count
    commands=reference['aux'][:,7:]
    assert commands.shape==(int(length.sum()),8) and torch.isfinite(commands).all()
    use=torch.arange(count)[None,:]<length[:,None]
    tape=torch.zeros((len(length),count,8),dtype=commands.dtype)
    tape[use]=commands
    return tape.transpose(0,1).contiguous().to(device),use.T.contiguous().to(device)


def select(torch,live,tape,inside,ongoing,use_tape):
    return torch.where((inside & ongoing & use_tape)[:,None],tape,live)


def follow(env,raw,actor,source,mode,seed,kk):
    import torch,hashlib,five
    from guard import execute,limits
    obs=Observer(raw,seed,'policy')
    try:
        get=env.get_observations()
        exact=hashlib.sha256()
        for key in sorted(get.keys()):
            exact.update(get[key].cpu().contiguous().numpy().tobytes())
        cap=limits(env.device,.9)
        g=torch.Generator(device=env.device).manual_seed(seed)
        count=375
        eps=torch.randn((count,LANES,8),device=env.device,generator=g)
        assert mode in ('c','o')
        assert torch.equal(kk,torch.arange(LANES,device=env.device))
        assert source['noise']==hashlib.sha256(eps.cpu().numpy().tobytes()).hexdigest()
        tape,allowed=schedule(source,count,env.device)
        active=torch.ones(LANES,dtype=torch.bool,device=env.device)
        flag=[]
        done=[]
        drawn=[]
        expected=[]
        for t in range(count):
            actor(get,stochastic_output=True)
            mu=actor.output_mean
            sd=actor.output_std
            assert mu.shape==sd.shape==(LANES,8)
            if t==0:
                assert (sd>0).all() and torch.equal(sd,sd[:1].expand_as(sd))
                scale=sd[0].clone()
            else:
                torch._assert_async((sd==scale).all(),'changed policy scale')
            cmd=execute(mu+eps[t]*sd,cap)
            drawn.append(mu[kk].clone())
            if t==0:
                first=cmd[kk].clone()
            cmd=select(torch,cmd,tape[t],allowed[t],active,mode=='o')
            expected.append(cmd[kk].clone())
            get,_,stop,_=env.step(cmd)
            y=torch.stack([raw.termination_manager.get_term(v) for v in KEYS],1).bool()
            assert stop.shape==active.shape
            active=active & ~stop.bool()
            done.append(stop.bool()[kk].clone())
            flag.append(y[kk])
        assert obs.i==count
        y=torch.stack(flag).transpose(0,1).cpu()
        assert torch.equal(torch.stack(done).t().cpu(),y.any(-1)) and y.any(-1).any(1).all()
        n=y.any(2).int().argmax(1)+1
        rows=torch.arange(count)[None,:]<n[:,None]
        valid=y[torch.arange(len(n)),n-1]
        assert not valid[:,0].any()
        def pack(v):
            return v.transpose(0,1).cpu()[rows].contiguous()
        aux=pack(obs.meta[:,kk])
        assert torch.equal(aux[:,7:],pack(torch.stack(expected)))
        return dict(start=obs.initial[kk].cpu(),limit=obs.limit[kk].cpu(),path=pack(obs.frames[:,kk]),
                    aux=aux,mu=pack(torch.stack(drawn)),eps=pack(eps[:,kk]),y=valid,length=n,
                    scale=scale.cpu(),raw=first.cpu(),bound=cap.cpu(),initial=exact.hexdigest(),
                    noise=hashlib.sha256(eps.cpu().numpy().tobytes()).hexdigest())
    finally:
        five.rates=obs.original


def run(self,torch,TASKS,bank,output,seed):
    env=self.env
    raw=env.unwrapped
    phase,mode,rep,ver=args(output)
    arm='a'
    origin=output.parent.parent/'case120clock'/f'{phase}a{rep}a.pt'
    ref_hash=digest(origin)
    ref=torch.load(origin,weights_only=True,map_location='cpu')
    assert ref['pins']==REF_PINS and ref['collector']==ORIGINAL and ref['model']==MODEL
    assert ref['phase']==phase and ref['arm']==arm and ref['rep']==rep and ref['ver']=='a'
    assert ref['ordinal']==GPU[int(phase[1])] and len(ref['rows'])==8
    assert ref['device']==torch.cuda.get_device_name()
    assert phase==os.environ['MECH_PHASE'] and raw.num_envs==LANES and seed==STREAMS[0]
    assert int(env.max_episode_length)==375
    engine=backend(raw,arm)
    assert ref['engine']==engine
    variant=raw.event_manager.get_term_cfg('assembly_variants').func
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    assert acc.state_data.shape==(INIT,72) and acc.state_cell_indices.shape==(INIT,)
    info=dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets)
    assert info['tasks']==list(TASKS)
    desired=torch.tensor([variant.variant_names.index(t) for t in TASKS],device=env.device).repeat_interleave(BLOCK)
    reset=acc._sampler.reset
    root=bank.parents[2]
    model=root/'sevenScale97'/KEY/'model_100000.pt'
    assert digest(model)==MODEL
    actor=self.alg.actor
    actor.load_state_dict(torch.load(model,map_location=env.device,weights_only=False)['actor_state_dict'])
    actor.eval()
    ids=torch.arange(LANES,device=env.device)
    rows=[]
    bid=int(phase[1])
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(GPU[bid])
    for j,(b,sig,base,i,src) in enumerate(bank_rows(root,bid),8*bid):
        draw=121600+j
        assert b['info']==info
        state=b['state'].to(env.device)
        cells=b['cells'].to(env.device)
        slots=src.to(env.device)
        acc.state_data.copy_(state)
        acc.state_cell_indices.copy_(cells)
        assert torch.equal(cells[slots]%5,ids//BLOCK)
        def force(*argv,**kw):
            return reset(*argv,state_ids=slots,**kw)
        torch.manual_seed(draw+48000)
        acc._sampler.reset=force
        try:
            env.reset()
        finally:
            acc._sampler.reset=reset
        assert torch.equal(acc.sampled_slots,slots) and torch.equal(acc.state_data[slots],state[slots])
        assert torch.equal(variant.variant_ids.long(),desired)
        assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
        q=raw.scene['robot'].data.joint_pos.torch.clone()
        assert torch.equal(q,state[slots,13:22])
        friction=coefficients(raw)
        assert hashlib.sha256(friction.numpy().tobytes()).hexdigest()==MU
        torch.manual_seed(draw+50000)
        clock=raw.sim.backend_manager.backend.solver_ops._clock_counts
        before=clock.numpy().copy()
        one=ref['rows'][i]
        assert (one['draw'],one['j'],one['bank'])==(draw,j,sig)
        assert torch.equal(one['slots'],src) and torch.equal(one['q'],q.cpu())
        assert torch.equal(one['friction'],friction)
        x=follow(env,raw,actor,one,mode,draw,ids)
        assert torch.equal(one['scale'],x['scale']) and torch.equal(one['bound'],x['bound'])
        x['first_delta']=int((x['raw']!=one['raw']).any(1).sum())
        calls=(clock.numpy().copy()-before).tolist()
        assert calls==timings(arm)[1],(j,calls,timings(arm))
        x['calls']=calls
        print('CONTACT_TICKS',j,*calls,flush=True)
        assert torch.equal(friction,coefficients(raw))
        x.update(seed=base+i,block=base,j=j,slots=src,q=q.cpu(),bank=sig,friction=friction,draw=draw)
        print('SOLVE_BATCH',j,base,i,len(x['path']),x['y'].sum(0).tolist(),flush=True)
        rows.append(x)
        import gc
        gc.collect()
    assert len(rows)==8 and backend(raw,arm)==engine
    d=dict(device=str(torch.cuda.get_device_name()),ordinal=GPU[bid],engine=engine,arm=mode,reference=ref_hash,rep=rep,ver=ver,phase=phase,pins=PINS,collector=digest(Path(__file__)),
           model=MODEL,initial=list(INITIAL),flags=list(KEYS),cols=list(COLS),aux=list(AUX),rows=rows)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(rows),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    output=Path(os.environ['RESULT'])
    phase,_,_,_=args(output)
    arm='a'
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert output.parent.parent==bank.parents[2] and not output.exists() and phase==os.environ['MECH_PHASE']
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(GPU[int(phase[1])])
    assert all(digest(BASE/k)==v for k,v in PINS.items())
    base=BASE/'evaluate.py'
    exec(compile(code_for(base.read_text()),str(base),'exec'),
         dict(__name__='__main__',__file__=str(base),run=run,arm=arm,configure_probe=configure))


if __name__=='__main__':
    main()

"""Diagnostic recovery after a single substituted command. No optimization or replay in training."""
from pathlib import Path
import os
from case_motion import EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,N,LANES,INIT,BLOCK
from case_motion import STREAMS,program,digest,COLLECT,LIFT,MODES,STEPS,motion

DESIGN='f575884b828c5e49f78eca48b55009f74af151b55bff7a7f898937367cc9b9e3'
MOTION='6e0349b663877e3ee5395213a56195a71ace40fce21f97c1e543b652ec281713'


GUARD='523566090bb2a6c50d38f367e45e9911a798cd98e56e71387c1d48e3f3348e41'
CONTROL='05edf3d7439d7206ab7cb67f0be429b71f79b5c3d20f9d0a6c3ee641db36ec8c'
from envelope_replay import pattern
from case_replay import KEY,MODEL,Observer
LEVELS=(1.,.9,.5,0.,1.)
MULT=48
FIXED=(15,81)


def layout(d,i):
    import torch
    pos=d['groups'][:,0]
    tasks=d['cells'][pos]%5
    g=torch.Generator().manual_seed(120905+i)
    assert [d['labels'][q]['key'] for q in pos]==d['keys']
    seed=torch.full((len(pos),MULT),-1,dtype=torch.long)
    for t in range(5):
        use=torch.where(tasks==t)[0]
        seq=torch.randperm(BLOCK,generator=g)+t*BLOCK
        seed[use]=seq[:len(use)*MULT].reshape(len(use),MULT)
    assert seed.min()>=0 and seed.unique().numel()==960
    ix=pos.repeat_interleave(MULT)
    return seed.flatten(),ix


def stream(d,phase):
    import torch
    assert phase in ('pilot','formal')
    base=120975 if phase=='formal' else 120943
    for j in range(2 if phase=='formal' else 1):
        kk,ix=layout(d,j)
        for k in (range(5) if phase=='formal' else (0,3,4)):
            yield 'scale',j,k,kk,ix,base+j
    ix=d['groups'][[d['keys'].index(q) for q in FIXED],0].repeat_interleave(256)
    assert not (d['cells'][ix]%5).any()
    g=torch.Generator().manual_seed(120937)
    orig=torch.stack([torch.randperm(256,generator=g)+j*256 for j in range(2)])
    for j in range(2 if phase=='formal' else 1):
        kk=orig.roll(73*j,1).flatten()
        for k in (range(4) if phase=='formal' else (0,)):
            yield 'scan',j,k,kk,ix,base+2+4*j+k


def grid(k,bound):
    import torch
    spec=pattern()[0][1:-1].flatten(0,1)
    a=spec.repeat(2,1)
    f=torch.tensor([1.,-1.]).repeat_interleave(512)
    span=slice(k*256,(k+1)*256)
    return torch.cat([a[span].to(bound.device)*bound,f[span,None].to(bound.device)],1).repeat(2,1)


def follow(env,raw,actor,tag,k,seed,kk):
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
                if tag=='scale':
                    cmd[kk,:7]*=LEVELS[k]
                else:
                    cmd[kk]=grid(k,cap)
                assert torch.equal(cmd,execute(cmd,cap))
            expected.append(cmd[kk].clone())
            get,_,stop,_=env.step(cmd)
            y=torch.stack([raw.termination_manager.get_term(v) for v in KEYS],1).bool()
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
    assert raw.num_envs==LANES and int(env.max_episode_length)==375 and seed==STREAMS[0]
    variant=raw.event_manager.get_term_cfg('assembly_variants').func
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    assert acc.state_data.shape==(INIT,72) and acc.state_cell_indices.shape==(INIT,)
    info=dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets)
    assert info['tasks']==list(TASKS)
    desired=torch.tensor([variant.variant_names.index(t) for t in TASKS],device=env.device).repeat_interleave(BLOCK)
    reset=acc._sampler.reset
    ids=torch.arange(LANES,device=env.device)
    def force(*args,**kw):
        return reset(*args,state_ids=ids,**kw)
    phase=os.environ['MECH_PHASE']
    whole=[]
    path=bank.parents[2]/'case120switch'/'designa.pt'
    assert digest(path)==DESIGN
    d=torch.load(path,weights_only=True,map_location='cpu')
    b=torch.load(bank,weights_only=True,map_location='cpu')
    assert b['info']==info and d['design']=='9d1c51ecc9ebc9ad9e1b5a05375ca9bd1508eabaf886e011c1c72f4315970ca9' and len(d['labels'])==64
    model=bank.parents[2]/'sevenScale97'/KEY/'model_100000.pt'
    assert digest(model)==MODEL
    actor=self.alg.actor
    actor.load_state_dict(torch.load(model,map_location=env.device,weights_only=False)['actor_state_dict'])
    actor.eval()
    for tag,j,k,kk,ix,draw in stream(d,phase):
        cells=b['cells'][d['pad']].clone()
        cells[kk]=d['cells'][ix].to(cells.dtype)
        assert torch.equal(cells%5,torch.arange(LANES)//BLOCK)
        pool=b['state'][d['pad']].clone()
        pool[kk]=d['states'][0,ix]
        expected=pool.to(env.device)
        acc.state_data[:LANES].copy_(expected)
        acc.state_cell_indices[:LANES].copy_(cells)
        acc._sampler.reset=force
        try:
            env.reset()
        finally:
            acc._sampler.reset=reset
        assert torch.equal(acc.sampled_slots,ids)
        assert torch.equal(acc.state_data[ids],expected)
        assert torch.equal(acc.state_cell_indices[ids].cpu(),cells)
        assert torch.equal(variant.variant_ids.long(),desired)
        assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
        q=raw.scene['robot'].data.joint_pos.torch.clone()
        assert torch.equal(q,expected[:,13:22])
        torch.manual_seed(draw+50000)
        v=follow(env,raw,actor,tag,k,draw,kk.to(env.device))
        v.update(tag=tag,rep=j,k=k,seed=draw,lanes=kk,q=q.cpu()[kk])
        print('FOLLOW_BATCH',tag,j,k,draw,len(kk),v['y'].sum(0).tolist(),flush=True)
        whole.append(v)
    d=dict(design=DESIGN,collector=digest(Path(__file__)),eval=EVAL,reader=READER,phase=phase,guard=GUARD,
           control=CONTROL,model=MODEL,flags=list(KEYS),initial=list(INITIAL),cols=list(COLS),aux=list(AUX),rows=whole)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(whole),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120follow'
    assert out.name.startswith(os.environ['MECH_PHASE']) and out.suffix=='.pt' and not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    base=BASE/'evaluate.py'
    assert digest(base)==EVAL and digest(BASE/'five.py')==FIVE
    assert digest(BASE/'case_replay.py')==READER and digest(BASE/'pose_replay.py')==PREVIOUS
    assert digest(BASE/'case_mechanics.py')==COLLECT
    assert digest(BASE/'case_lift.py')==LIFT
    assert digest(BASE/'case_motion.py')==MOTION
    assert digest(BASE/'guard.py')==GUARD
    assert digest(BASE/'envelope_replay.py')==CONTROL
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

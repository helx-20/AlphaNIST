"""Reapply the recorded actions on the original lanes, shifted lanes, and original lanes again."""
from pathlib import Path
import os
from case_motion import EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,N,LANES,INIT,BLOCK
from case_motion import STREAMS,program,digest,COLLECT,LIFT,MODES,STEPS,motion

from case_lift import draw,SEEDS
from case_replay import MODEL,Observer
import json,hashlib
DESIGN='3ad87fd0d73147e0915a12a5dfce3084467cdbfaa76050340b931f60d9482802'
MOTION='6e0349b663877e3ee5395213a56195a71ace40fce21f97c1e543b652ec281713'
GUARD='523566090bb2a6c50d38f367e45e9911a798cd98e56e71387c1d48e3f3348e41'
SHIFTS=(0,137,0)


def panel(root,phase):
    import torch
    assert phase in ('pilot','formal')
    file=BASE/'tapeDesign120.json'
    assert digest(file)==DESIGN
    a=json.loads(file.read_bytes())
    assert a['model']==MODEL and a['source']==READER and len(a['records'])==40
    for j,seed in enumerate(SEEDS):
        if phase=='pilot' and j:
            break
        bank=root/'fiveBanks'/str(seed)/'bank.pt'
        sig=digest(bank)
        b=torch.load(bank,weights_only=True,map_location='cpu')
        assert b['state'].shape==(INIT,72) and b['cells'].shape==(INIT,)
        for i in range(8 if phase=='formal' else 1):
            src=a['records'][8*j+i]
            assert src['order']==j and src['group']==i and src['proof']['bank']==sig
            f=root/'case119cpolicy'/str(seed)/f'{seed+i}.pt'
            assert digest(f)==src['proof']['data']
            doc=torch.load(f,weights_only=True,map_location='cpu')
            assert doc['collector']==READER and doc['model']==MODEL
            slots=torch.tensor(doc['row']['slots'])
            assert torch.equal(slots,torch.from_numpy(draw(b['cells'],seed+i)))
            assert doc['seed']==seed+i and doc['row']['lane']==list(range(LANES))
            n=torch.tensor(doc['row']['length'])
            cmd=doc['aux'][:,7:].contiguous()
            assert hashlib.sha256(cmd.numpy().tobytes()).hexdigest()==src['action']
            assert cmd.shape==(int(n.sum()),8) and torch.isfinite(cmd).all()
            assert int(n.min())>=1 and int(n.max())<=375
            yield b,sig,seed,i,slots,n,cmd


def permutation(torch,shift):
    return torch.arange(LANES).reshape(5,BLOCK).roll(shift,1).flatten()


def actions(torch,n,cmd,order):
    t=int(n.max())
    active=torch.arange(t)[None,:]<n[:,None]
    prog=torch.zeros(LANES,t,8,dtype=cmd.dtype)
    prog[:,:,7]=1.
    prog[active]=cmd
    return prog[order].transpose(0,1).contiguous()


def track(env,raw,seed,n,cmd,order):
    import torch,five
    from guard import execute,limits
    prog=actions(torch,n,cmd,order).to(env.device)
    assert torch.equal(execute(prog.flatten(0,1),limits(env.device,.9)),prog.flatten(0,1))
    inv=order.argsort().to(env.device)
    obs=Observer(raw,seed,'policy')
    try:
        hit=[]
        closed=[]
        torch.manual_seed(seed+50000)
        for a in prog:
            _,_,end,_=env.step(a)
            y=torch.stack([raw.termination_manager.get_term(v) for v in KEYS],1).bool()
            hit.append(y)
            closed.append(end.bool().clone())
        assert obs.i==len(prog)
        event=torch.stack(hit)[:,inv].transpose(0,1).cpu()
        assert torch.equal(event.any(-1),torch.stack(closed)[:,inv].t().cpu())
        stop=event.any(2)
        first=torch.where(stop.any(1),stop.int().argmax(1)+1,n)
        common=torch.minimum(n,first)
        y=event[torch.arange(LANES),common-1]
        assert not y[:,0].any()
        rows=torch.arange(len(prog))[None,:]<common[:,None]
        def pack(x):
            return x[:len(prog),inv].transpose(0,1).cpu()[rows].contiguous()
        aux=pack(obs.meta)
        assert torch.equal(aux[:,7:],pack(prog))
        return dict(start=obs.initial[inv].cpu(),limit=obs.limit[inv].cpu(),length=common,
                    y=y,path=pack(obs.frames),aux=aux)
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
    phase=os.environ['MECH_PHASE']
    rows=[]
    root=bank.parents[2]
    for b,sig,seed,i,src,n,cmd in panel(root,phase):
        assert b['info']==info
        state=b['state'].to(env.device)
        cells=b['cells'].to(env.device)
        for m,shift in enumerate(SHIFTS):
            acc.state_data.copy_(state)
            acc.state_cell_indices.copy_(cells)
            order=permutation(torch,shift)
            slots=src[order].to(env.device)
            assert torch.equal(cells[slots]%5,torch.arange(LANES,device=env.device)//BLOCK)
            def force(*args,**kw):
                return reset(*args,state_ids=slots,**kw)
            acc._sampler.reset=force
            try:
                env.reset()
            finally:
                acc._sampler.reset=reset
            assert torch.equal(acc.sampled_slots,slots)
            assert torch.equal(acc.state_data[slots],state[slots])
            assert torch.equal(variant.variant_ids.long(),desired)
            assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
            q=raw.scene['robot'].data.joint_pos.torch.clone()
            assert torch.equal(q,state[slots,13:22])
            v=track(env,raw,seed+i,n,cmd,order)
            v.update(seed=seed+i,block=seed,m=m,order=order,slots=src,q=q.cpu()[order.argsort()],bank=sig)
            print('TAPE_BATCH',seed,i,m,len(v['path']),v['y'].sum(0).tolist(),flush=True)
            rows.append(v)
            # Observer stores a bound method referencing itself and its device buffers.
            import gc
            gc.collect()
    d=dict(design=DESIGN,collector=digest(Path(__file__)),eval=EVAL,reader=READER,phase=phase,guard=GUARD,
           flags=list(KEYS),initial=list(INITIAL),cols=list(COLS),aux=list(AUX),rows=rows)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(rows),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120tape'
    assert out.name.startswith(os.environ['MECH_PHASE']) and out.suffix=='.pt' and not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    base=BASE/'evaluate.py'
    assert digest(base)==EVAL and digest(BASE/'five.py')==FIVE
    assert digest(BASE/'case_replay.py')==READER and digest(BASE/'pose_replay.py')==PREVIOUS
    assert digest(BASE/'case_mechanics.py')==COLLECT
    assert digest(BASE/'case_lift.py')==LIFT
    assert digest(BASE/'case_motion.py')==MOTION
    assert digest(BASE/'guard.py')==GUARD
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

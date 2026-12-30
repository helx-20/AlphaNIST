"""Read back the three stored-bank acceptance predicates. Do not act or edit the assets."""
from pathlib import Path
import sys,os
import numpy as np
from case_lift import EVAL,FIVE,PREVIOUS,SEEDS,BASE,READER,BANK,LANES,INIT,BLOCK,STREAMS,program,digest,COLLECT,lists
from case_replay import before,INITIAL

LIFT='96e0944306bff3e4e73505013c551a64faf97f4152fe3391fa43072c1f5004e4'
COND=('object_collision_free','robot_collision_free','object_in_bound')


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
    hashes=[]
    for k,h,b,plans in lists(bank.parents[2],phase):
        hashes.append(h)
        assert b['info']==info
        state=b['state'].to(env.device)
        cells=b['cells'].to(env.device)
        assert state.dtype==acc.state_data.dtype
        for order,i,slots,use in plans:
            index=torch.tensor(slots,device=env.device)
            orig=state[index]
            acc.state_data[:LANES].copy_(orig)
            acc.state_cell_indices[:LANES].copy_(cells[index])
            acc._sampler.reset=force
            try:
                env.reset()
            finally:
                acc._sampler.reset=reset
            assert torch.equal(acc.sampled_slots,ids)
            assert torch.equal(acc.state_data[ids],orig)
            assert torch.equal(acc.state_cell_indices[ids],cells[index])
            assert torch.equal(variant.variant_ids.long(),desired)
            assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
            robot=raw.scene['robot']
            p,_,_=before(raw)
            q=robot.data.joint_pos.torch.clone()
            assert torch.equal(q,orig[:,13:22])
            terms=acc.acceptance_conditions
            assert set(terms)==set(COND)
            checks=[]
            depths=[]
            import warp as wp
            for j,name in enumerate(COND):
                item=terms[name]
                flags=item.func(raw,ids,**item.params).clone()
                assert flags.dtype==torch.bool and flags.shape==(LANES,)
                checks.append(flags)
                if j<2:
                    fn=item.func
                    threshold=(-.0005,-.002)[j]
                    assert fn.cfg.min_dist==threshold and not fn.cfg.min_dist_by_obstacle
                    b,n=len(fn.body_ids),fn.cfg.num_points
                    assert n==(256,1024)[j]
                    size=LANES*b*n
                    r=wp.to_torch(fn.wp_signs)[:size].reshape(LANES,b,n).amin((1,2))
                    assert torch.equal(r>=threshold,flags) and torch.isfinite(r).all()
                    depths.append(r)
            held=terms[COND[0]].func
            idx=desired[::BLOCK].long()
            pts=held.local_pts[idx,0]
            assert pts.shape==(5,256,3)
            if not whole:
                sample=pts.cpu().clone()
                print("GATE_TASKS",list(TASKS),idx.tolist(),flush=True)
            else:
                assert torch.equal(pts.cpu(),sample)
            y=torch.stack(checks,1).cpu()
            v=dict(group=k,order=order,index=i,q=q.cpu(),slot=torch.from_numpy(slots),
                   used=torch.from_numpy(use),start=p.cpu(),y=y,gap=torch.stack(depths,1).cpu())
            assert torch.equal(raw.scene['robot'].data.joint_pos.torch,q)
            print('GATE_BATCH',k,order,i,int(use.sum()),(~y[v['used']]).sum(0).tolist(),flush=True)
            whole.append(v)
    d=dict(banks=hashes,collector=digest(Path(__file__)),eval=EVAL,reader=READER,phase=phase,
           gates=list(COND),sample=sample,initial=list(INITIAL),rows=whole)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(whole),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case119accept'
    assert out.name.startswith(os.environ['MECH_PHASE']) and out.suffix=='.pt' and not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    base=BASE/'evaluate.py'
    assert digest(base)==EVAL and digest(BASE/'five.py')==FIVE
    assert digest(BASE/'case_replay.py')==READER and digest(BASE/'pose_replay.py')==PREVIOUS
    assert digest(BASE/'case_mechanics.py')==COLLECT
    assert digest(BASE/'case_lift.py')==LIFT
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

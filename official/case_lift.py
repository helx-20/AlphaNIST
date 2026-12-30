"""Read-only paired controls with identical object/fixture, finger spacing, action and lane.
Use only reset state banks. No actor, classifier, optimizer, prior result or sampler update.
"""
import sys,os,json
from pathlib import Path
import numpy as np
from case_replay import EVAL,FIVE,PREVIOUS,SEEDS,SUMMARY
from case_mechanics import BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,N,LANES,INIT,BLOCK,STREAMS
from case_mechanics import layout,first,program,digest

COLLECT='8f6c31a27ee14b5958e9ec5e7477a448a1d53a941c035357b46801e66e6f8a68'
SAFE=(0.,-.5,0.,-1.45,0.,1.2,0.)
ARMS=('saved','raised','repeat')
MODES=('open','close')


def draw(cells,seed):
    import torch
    g=torch.Generator().manual_seed(seed)
    ids=[]
    for task in range(5):
        pick=torch.where(cells%5==task)[0]
        ids.append(pick[torch.randint(len(pick),(BLOCK,),generator=g)])
    return torch.cat(ids).numpy()


def lists(root,phase):
    import torch
    assert phase in ('pilot','formal')
    report=BASE/'sevenScaleCheck97.json'
    assert digest(report)==SUMMARY
    proofs=json.loads(report.read_bytes())['records']
    for ix,bank_seed in enumerate((0,*SEEDS)):
        if ix:
            r=proofs[ix-1]
            assert r['seed']==bank_seed
            path=root/'fiveBanks'/str(bank_seed)/'bank.pt'
            h=r['bank']
        else:
            path=root/'target20'/'pool62'/'shared.pt'
            h=BANK
        assert digest(path)==h
        b=torch.load(path,map_location='cpu',weights_only=True)
        s,c=b['state'],b['cells']
        assert s.shape==((INIT if ix else N),72) and c.shape==s.shape[:1]
        assert s.isfinite().all() and not s[:,22:31].count_nonzero()
        assert torch.equal(s[:,20],s[:,21])
        assert ((s[:,20]>=0)&(s[:,20]<=.04)).all()
        assert (s[:,61]<.526).all() and (s[:,47]<.022).all()
        plans=[]
        if ix:
            for i in range(8 if phase=='formal' else 1):
                plans.append((bank_seed,i,draw(c,bank_seed+i),np.ones(LANES,dtype=bool)))
        else:
            for order in STREAMS:
                slots,good=layout(c.numpy(),order)
                for i in range(len(slots) if phase=='formal' else 1):
                    plans.append((order,i,slots[i],good[i]))
        yield ix,h,b,plans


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
    safe=torch.tensor(SAFE,device=env.device)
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
            moved=orig.clone()
            moved[:,13:20]=safe
            assert torch.equal(orig[:,:13],moved[:,:13]) and torch.equal(orig[:,20:],moved[:,20:])
            for m in MODES:
                for arm in ARMS:
                    expected=moved if arm=='raised' else orig
                    acc.state_data[:LANES].copy_(expected)
                    acc.state_cell_indices[:LANES].copy_(cells[index])
                    acc._sampler.reset=force
                    try:
                        env.reset()
                    finally:
                        acc._sampler.reset=reset
                    assert torch.equal(acc.sampled_slots,ids)
                    assert torch.equal(acc.state_data[ids],expected)
                    assert torch.equal(acc.state_cell_indices[ids],cells[index])
                    assert torch.equal(variant.variant_ids.long(),desired)
                    assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
                    robot=raw.scene['robot']
                    q=robot.data.joint_pos.torch.clone()
                    torch.manual_seed(order+i+50000)
                    v=first(env,raw,variant,order+i,m)
                    v.update(group=k,order=order,index=i,mode=m,arm=arm,q=q.cpu(),
                             slot=torch.from_numpy(slots),used=torch.from_numpy(use))
                    print('LIFT_BATCH',k,order,i,m,arm,int(use.sum()),v['y'][v['used']].sum(0).tolist(),flush=True)
                    whole.append(v)
    d=dict(banks=hashes,collector=digest(Path(__file__)),eval=EVAL,reader=READER,phase=phase,
           safe=list(SAFE),flags=list(KEYS),initial=list(INITIAL),cols=list(COLS),aux=list(AUX),rows=whole)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(whole),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case119lift'
    assert out.name.startswith(os.environ['MECH_PHASE']) and out.suffix=='.pt' and not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    base=BASE/'evaluate.py'
    assert digest(base)==EVAL and digest(BASE/'five.py')==FIVE
    assert digest(BASE/'case_replay.py')==READER and digest(BASE/'pose_replay.py')==PREVIOUS
    assert digest(BASE/'case_mechanics.py')==COLLECT
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

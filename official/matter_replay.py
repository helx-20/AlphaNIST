"""Observe startup material writes and solver coefficients throughout the unchanged event sequence."""
from pathlib import Path
import os
from case_motion import EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,N,LANES,INIT,BLOCK
from case_motion import STREAMS,program,digest,COLLECT,LIFT,MODES,STEPS,motion

DESIGN='f575884b828c5e49f78eca48b55009f74af151b55bff7a7f898937367cc9b9e3'
MOTION='6e0349b663877e3ee5395213a56195a71ace40fce21f97c1e543b652ec281713'


GUARD='523566090bb2a6c50d38f367e45e9911a798cd98e56e71387c1d48e3f3348e41'
from envelope_replay import probe
CONTROL='05edf3d7439d7206ab7cb67f0be429b71f79b5c3d20f9d0a6c3ee641db36ec8c'
import functools
SOURCES=('held_asset_material','fixed_asset_material','robot_material')
history=[]


def grab(term,name):
    import warp as wp
    import torch
    obj=getattr(term,'_impl',term)
    target=wp.to_torch(obj._friction_binding)
    indices=obj._shape_indices
    raw=wp.to_torch(obj._newton_manager.backend.model.shape_material_mu)
    assert raw.ndim==1 and raw.is_contiguous() and target.ndim==2 and len(target)==LANES
    offset=(target.data_ptr()-raw.data_ptr())//raw.element_size()
    rows=torch.arange(len(target))[:,None]*target.stride(0)+indices[None,:].cpu()*target.stride(1)+offset
    result=dict(name=name,asset=term.asset_cfg.name,limits=list(obj._static_friction_range),
                selected=target[:,indices.to(target.device)].cpu().clone(),flat=raw.cpu().clone())
    result['map']=rows if int(rows.max())<len(raw) and int(rows.min())>=0 else None
    return result


def trace(cfg):
    types=set()
    for k in SOURCES:
        c=getattr(cfg.events,k)
        print('MAT_CONFIG',k,c.mode,c.params['static_friction_range'],c.params['asset_cfg'].name,flush=True)
        types.add(c.func)
    assert len(types)==1
    cls=types.pop()
    prev=cls.__call__
    @functools.wraps(prev)
    def observe(self,*a,**kw):
        name=self.asset_cfg.name
        entry=grab(self,'before')
        result=prev(self,*a,**kw)
        after=grab(self,'after')
        n=int((entry['flat']!=after['flat']).sum())
        print('MAT_EVENT',name,n,tuple(after['selected'].shape),float(after['selected'].min()),float(after['selected'].max()),flush=True)
        history.append((entry,after))
        return result
    cls.__call__=observe


def current(raw,torch,name):
    import warp as wp
    m=raw.sim.backend_manager.backend
    sig=[grab(raw.event_manager.get_term_cfg(k).func,name) for k in SOURCES]
    geo=wp.to_torch(m.solver.mjw_model.geom_friction).cpu().clone()
    bind=wp.to_torch(m.solver.mjc_geom_to_newton_shape).cpu().long()
    body=wp.to_torch(m.model.shape_body).cpu().long()
    valid=bind>=0
    print('MAT_AUDIT',name,tuple(geo.shape),tuple(bind.shape),tuple(body.shape),flush=True)
    print('MAT_RANGE',name,[(a['asset'],a['limits'],float(a['selected'].min()),float(a['selected'].max()),a['map'] is not None) for a in sig],flush=True)
    if geo.shape[:2]==bind.shape:
        print('MAT_MODEL',name,int((geo[:,:,0][valid]!=sig[0]['flat'][bind[valid]]).sum()),int(valid.sum()),flush=True)
    return dict(where=name,coefficients=sig,materials=geo,binding=bind,body=body)


def run(self,torch,TASKS,bank,output,seed):
    env=self.env
    raw=env.unwrapped
    assert raw.num_envs==LANES and int(env.max_episode_length)==375 and seed==STREAMS[0]
    phase=os.environ['MECH_PHASE']
    start=current(raw,torch,'entry')
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    state=torch.load(bank,map_location='cpu',weights_only=True)
    d=bank.parents[2]/'case120switch'/'designa.pt'
    assert digest(d)==DESIGN
    spec=torch.load(d,map_location='cpu',weights_only=True)
    ids=torch.arange(LANES,device=env.device)
    reset=acc._sampler.reset
    def force(*a,**kw):
        return reset(*a,state_ids=ids,**kw)
    lanes=spec['lanes'].flatten()
    idx=spec['groups'][:,0].repeat_interleave(8)
    positions=state['state'][spec['pad']].clone()
    cells=state['cells'][spec['pad']].clone()
    positions[lanes]=spec['states'][0,idx]
    cells[lanes]=spec['cells'][idx].to(cells.dtype)
    acc.state_data[:LANES].copy_(positions)
    acc.state_cell_indices[:LANES].copy_(cells)
    acc._sampler.reset=force
    try:
        env.reset()
    finally:
        acc._sampler.reset=reset
    assert torch.equal(acc.sampled_slots,ids)
    assert torch.equal(acc.state_data[ids].cpu(),positions)
    after=current(raw,torch,'reset')
    act=torch.zeros(LANES,8)
    act[:,7]=1.
    act[lanes]=spec['actions'][idx]
    torch.manual_seed(seed+50000)
    v=probe(env,raw,torch,seed,act.to(env.device))
    end=current(raw,torch,'after_action')
    print('MAT_STEPS',len(history),len(lanes),flush=True)
    with output.open('xb') as f:
        torch.save(dict(history=history,base=start,reset=after,end=end,panel=v,phase=phase,source=digest(Path(__file__)),design=DESIGN),f)
    print('MECH_SAVED',phase,1,digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120matter'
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
    needle="    return make(task, **kwargs)"
    assert code.count(needle)==1
    code=code.replace(needle,'        trace(cfg)\n'+needle)
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run,trace=trace))


if __name__=='__main__':
    main()

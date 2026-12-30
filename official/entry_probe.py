"""Check stale targets after the new actuator write and before physics. No optimization."""
from pathlib import Path
import os,hashlib,json,gc
from ease_replay import (EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,LANES,INIT,BLOCK,
                         STREAMS,program,digest,COLLECT,LIFT,GUARD,MOTION,OBSERVER,MODEL,DESIGN,
                         panel,scheduled,coefficients)
from envelope_replay import probe
EASE='5a89372ebd3cac0ab4905fb8492d7bde58269789fb6f77a531c2b33a76eabdda'
CONTROL='05edf3d7439d7206ab7cb67f0be429b71f79b5c3d20f9d0a6c3ee641db36ec8c'
PIN='ac30e9987d78b2ddb3f7d21b1413029734fea8488009b148f865ea08b35a16f0'
NAMES=('normal','zero','again','twice','double_zero')


def order(j):
    # Each condition occurs first eight times in the 40-batch run.
    return [(j+k*(1 if j%2==0 else -1))%5 for k in range(5)]


def source(root,phase):
    import torch
    note=json.loads((BASE/('ease120'+phase+'.json')).read_bytes())
    p=note['proof']
    binary=EASE if phase=='formal' else '53fcd8e11d579fabc35455dea934dccf9b1f542d1359cb666f9ca560d6309ecd'
    assert p['model']==MODEL and p['collector']==binary and p['phase']==phase and p['batches']==scheduled(phase)
    f=root/'case120ease'/(phase+'a.pt')
    with f.open('rb') as h:
        assert hashlib.file_digest(h,'sha256').hexdigest()==p['source']
    data=torch.load(f,weights_only=True,map_location='cpu',mmap=True)['rows']
    for j,(b,sig,seed,i,src) in enumerate(panel(root,phase)):
        x,y,z=data[3*j:3*j+3]
        assert x['m']==0 and x['block']==seed and x['seed']==seed+i and x['bank']==sig
        assert x['noise']==p['keys'][j]['noise']
        assert torch.equal(src,x['slots']) and torch.equal(x['raw'],y['raw']) and torch.equal(x['raw'],z['raw'])
        assert hashlib.sha256(x['raw'].numpy().tobytes()).hexdigest()==p['keys'][j]['first']
        yield b,sig,seed,i,src,x['raw'],p['source']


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
    import warp as wp
    from isaaclab_tasks.contrib.nist.utils.reset_state import get_reset_state
    ids=torch.arange(LANES,device=env.device)
    core=raw.sim.backend_manager.backend
    robot=raw.scene['robot']
    mode=str(core.deterministic_mode)
    print('RESET_MODE',mode,flush=True)
    warm=wp.to_torch(core.solver.mjw_data.qacc_warmstart)
    assert warm.ndim==2 and warm.shape[0]==LANES
    import target_trace
    trace=digest(Path(target_trace.__file__))
    assert trace=='e87aa7ea066502dbaa1e72e5dbf3226fde42030bd83384739a62cbed440d4360'
    meter=target_trace.Capture(raw)
    def record():
        st=get_reset_state(raw,ids,acc.reset_assets,is_relative=True).cpu().clone()
        geom=coefficients(raw)
        assert hashlib.sha256(geom.numpy().tobytes()).hexdigest()==PIN
        target=robot.data.joint_pos_target.torch
        assert target.ndim==2 and target.shape[0]==LANES
        return dict(relative=st,warm=warm.cpu().clone(),target=target.cpu().clone(),
                    seed_action=raw.action_manager.action.cpu().clone())
    for j,(b,sig,seed,i,src,commands,ref) in enumerate(source(root,phase)):
        assert b['info']==info
        state=b['state'].to(env.device)
        cells=b['cells'].to(env.device)
        slots=src.to(env.device)
        assert torch.equal(cells[slots]%5,torch.arange(LANES,device=env.device)//BLOCK)
        def force(*args,**kw):
            return reset(*args,state_ids=slots,**kw)
        def place():
            acc.state_data.copy_(state)
            acc.state_cell_indices.copy_(cells)
            acc._sampler.reset=force
            try:
                env.reset()
            finally:
                acc._sampler.reset=reset
            assert torch.equal(acc.sampled_slots,slots) and torch.equal(acc.state_data[slots],state[slots])
            assert torch.equal(variant.variant_ids.long(),desired)
            assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
            assert torch.equal(robot.data.joint_pos.torch,state[slots,13:22])
        for k in order(j):
            torch.manual_seed(55160+j)
            place()
            act=commands.to(env.device)
            before=act.clone()
            if k in (1,4):
                before[:,:7]=0.
            prep=probe(env,raw,torch,seed,before)
            place()
            initial=record()
            if k in (3,4):
                place()
            now=record() if k in (3,4) else initial
            torch.manual_seed(71160+j)
            v,first=meter.step(probe,env,raw,torch,seed,act)
            print('RESET_BATCH',j,seed,i,k,len(v['post']),v['y'].sum(0).tolist(),flush=True)
            rows.append(dict(bank=sig,base=seed,seed=seed+i,j=j,k=k,slots=src,prep=prep,
                             after_one=initial,measured=now,row=v,first=first))
            gc.collect()
    assert len(rows)==5*scheduled(phase)
    data=dict(trace=trace,backend=meter.stamp,model=MODEL,source=ref,design=DESIGN,collector=digest(Path(__file__)),eval=EVAL,reader=READER,
              guard=GUARD,control=CONTROL,ease=EASE,geom=PIN,mode=mode,phase=phase,names=list(NAMES),
              flags=list(KEYS),initial=list(INITIAL),cols=list(COLS),aux=list(AUX),rows=rows)
    with output.open('xb') as f:
        torch.save(data,f)
    print('MECH_SAVED',phase,len(rows),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120entry'
    assert out.name.startswith(os.environ['MECH_PHASE']) and out.suffix=='.pt' and not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    base=BASE/'evaluate.py'
    assert digest(base)==EVAL and digest(BASE/'five.py')==FIVE
    assert digest(BASE/'case_replay.py')==READER and digest(BASE/'pose_replay.py')==PREVIOUS
    assert digest(BASE/'case_mechanics.py')==COLLECT
    assert digest(BASE/'case_lift.py')==LIFT
    assert digest(BASE/'case_motion.py')==MOTION
    assert digest(BASE/'guard.py')==GUARD
    assert digest(BASE/'follow_replay.py')==OBSERVER
    assert digest(BASE/'ease_replay.py')==EASE
    assert digest(BASE/'envelope_replay.py')==CONTROL
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

"""Full-episode R12 control. Store all solver velocities before each reset."""
from pathlib import Path
import os
from ease_replay import (EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,LANES,INIT,BLOCK,
                         STREAMS,program,digest,COLLECT,LIFT,MODEL,DESIGN,MOTION,GUARD,KEY,follow,LEVELS,
                         OBSERVER,panel,scheduled,coefficients)
EASE='5a89372ebd3cac0ab4905fb8492d7bde58269789fb6f77a531c2b33a76eabdda'
from case_lift import SAFE,SEEDS
from case_replay import Observer
import json,sys
PLAN='9b1bdd7f3c97d0248719ea9a57011f3782effaf7edb244982d2bdd37b0584478'
KINEMATICS='9b1a0f34acd3b6fb0bca63980e36b113b5158578be17cb221e12f9ac3de65d19'
CHECK='917b56a1521b5856bdb2c5703ee8fdad083ad458b3846e203e71bfd57b78fd19'
SL=slice(3*BLOCK,4*BLOCK)
EXAMPLE=(2,1,1808)
MODES=('raised_open','saved_close','saved_open','raised_close','policy')


def methods(phase):
    assert phase in ('pilot','formal')
    return MODES[:2] if phase=='pilot' else MODES


def setup(root):
    import torch
    path=BASE/'caseMotion119.json'
    assert digest(path)==CHECK
    item=json.loads(path.read_bytes())['evaluation']['rows']['R12']
    assert item['examples']==[179] and item['task']==3 and item['tag']==0 and item['length']==[168]
    k,u,l=EXAMPLE
    b,sig,seed,i,src=next(t for t in panel(root,'formal') if t[2]==SEEDS[k] and t[3]==u)
    slots=src.clone()
    slots[SL]=int(src[l])
    assert torch.all(b['cells'][slots[SL]]==3)
    state=b['state'][slots]
    assert torch.allclose(state[l,59:62]*1000,torch.tensor(item['held']),rtol=0,atol=.001)
    return b,sig,slots


class Record(Observer):
    def __init__(self,raw,seed):
        import torch
        self.obj=raw.scene['held_asset'].data
        self.read=digest(Path(sys.modules[type(self.obj).__module__].__file__))
        print('CYLINDER_DATA',self.read,flush=True)
        assert self.read==KINEMATICS
        self.org=getattr(raw.scene.env_origins,'torch',raw.scene.env_origins)
        self.com=torch.empty((375,BLOCK,9),dtype=torch.float32,device=raw.device)
        super().__init__(raw,seed,'policy')

    def record(self,f,local,fail):
        import torch
        self.com[self.i].copy_(torch.cat((self.obj.root_com_pos_w.torch[SL]-self.org[SL],
                                          self.obj.root_com_vel_w.torch[SL]),1))
        return super().record(f,local,fail)


def execute_trial(env,raw,actor,mode,draw):
    import torch,five,hashlib
    from guard import execute,limits
    obs=Record(raw,draw)
    try:
        get=env.get_observations()
        cap=limits(env.device,.9)
        gen=torch.Generator(device=env.device).manual_seed(draw)
        eps=torch.randn((375,LANES,8),device=env.device,generator=gen)
        flags=[]
        mu=[]
        done=[]
        cmd=torch.zeros((LANES,8),device=env.device)
        cmd[:,7]=1 if mode.endswith('open') else -1
        std=None
        for t in range(375):
            if mode=='policy':
                actor(get,stochastic_output=True)
                mean=actor.output_mean
                sd=actor.output_std
                if not t:
                    std=sd[0].clone()
                torch._assert_async((std==sd).all(),'varying noise')
                mu.append(mean[SL].clone())
                cmd=execute(mean+sd*eps[t],cap)
            get,_,stop,_=env.step(cmd)
            flags.append(torch.stack([raw.termination_manager.get_term(k) for k in KEYS],1).bool()[SL].clone())
            done.append(stop.bool()[SL].clone())
        y=torch.stack(flags).transpose(0,1).cpu()
        assert obs.i==375 and torch.equal(torch.stack(done).t().cpu(),y.any(2)) and y.any(2).any(1).all()
        n=y.any(2).int().argmax(1)+1
        valid=y[torch.arange(BLOCK),n-1]
        assert not valid[:,0].any()
        used=torch.arange(375)[None,:]<n[:,None]
        def pack(x):
            return x.transpose(0,1).contiguous().cpu()[used].contiguous()
        d=dict(path=pack(obs.frames[:,SL]),aux=pack(obs.meta[:,SL]),com=pack(obs.com),
               start=obs.initial[SL].cpu(),limit=obs.limit[SL].cpu(),length=n,y=valid)
        if mode=='policy':
            d.update(scale=std.cpu(),mu=pack(torch.stack(mu)),eps=pack(eps[:,SL]),bound=cap.cpu(),
                     noise=hashlib.sha256(eps.cpu().numpy().tobytes()).hexdigest())
        else:
            assert torch.equal(d['aux'][:,7:],cmd[SL].cpu().repeat_interleave(n,0))
        return d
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
    model=root/'sevenScale97'/KEY/'model_100000.pt'
    assert digest(model)==MODEL and LEVELS==(1.,.9,.5,0.,1.)
    actor=self.alg.actor
    actor.load_state_dict(torch.load(model,map_location=env.device,weights_only=False)['actor_state_dict'])
    actor.eval()
    b,sig,slots=setup(root)
    assert b['info']==info
    src=b['state'][slots].to(env.device)
    index=torch.arange(LANES,device=env.device)
    cells=b['cells'][slots].to(env.device)
    assert torch.equal(cells%5,index//BLOCK)
    draw=120972 if phase=='formal' else 120971
    def force(*args,**kw):
        return reset(*args,state_ids=index,**kw)
    for mode in methods(phase):
        expected=src.clone()
        if mode.startswith('raised'):
            expected[SL,13:20]=torch.tensor(SAFE,device=env.device)
        acc.state_data[:LANES].copy_(expected)
        acc.state_cell_indices[:LANES].copy_(cells)
        acc._sampler.reset=force
        try:
            env.reset()
        finally:
            acc._sampler.reset=reset
        assert torch.equal(acc.sampled_slots,index) and torch.equal(acc.state_data[index],expected)
        assert torch.equal(acc.state_cell_indices[index],cells)
        assert torch.equal(variant.variant_ids.long(),desired)
        assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
        q=raw.scene['robot'].data.joint_pos.torch[SL].clone()
        assert torch.equal(q,expected[SL,13:22])
        mu=coefficients(raw)
        torch.manual_seed(draw+50000)
        v=execute_trial(env,raw,actor,mode,draw)
        assert torch.equal(mu,coefficients(raw))
        v.update(mode=mode,draw=draw,q=q.cpu(),friction=mu)
        rows.append(v)
        print('CYLINDER_BATCH',mode,len(v['path']),v['y'].sum(0).tolist(),flush=True)
        import gc
        gc.collect()
    d=dict(model=MODEL,design=DESIGN,collector=digest(Path(__file__)),eval=EVAL,reader=READER,guard=GUARD,
           observer=OBSERVER,ease=EASE,plan=PLAN,data=KINEMATICS,case=CHECK,source=sig,slots=slots,
           flags=list(KEYS),initial=list(INITIAL),cols=list(COLS),aux=list(AUX),phase=phase,rows=rows)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(rows),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120cylinder'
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
    assert digest(BASE/'ease_replay.py')==EASE and digest(BASE/'CYLINDER_PLAN_CN.md')==PLAN
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

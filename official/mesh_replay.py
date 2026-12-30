"""Trace the native material copy at reset, then repeat selection with alternating half-lane controls."""
import os,inspect,functools
from pathlib import Path
import matter_replay as startup
from matter_replay import EVAL,FIVE,BASE,DESIGN,READER,PREVIOUS,COLLECT,LIFT,MOTION,GUARD,CONTROL,BANK
from matter_replay import LANES,history,current,program,digest,grab,SOURCES

ORIGINAL='b63c841f38d19763cfe749e8a27a0655ec3aaa6142dc0cadf1b760e68b23d049'
NATIVE='8102d2b7978610fa5faceb8aadad0c96e1b3b93d31e31ced4c5eb548b7db4389'
RIGID='aa0daaec741ef32a6beeb891de64297deb582ac5bf1148e19e83e28d371976a6'
path=[]
stage='startup'


def trace(cfg):
    import newton as nt,warp as wp,torch
    startup.trace(cfg)
    select=nt.Model.select_body_variants
    assert digest(Path(inspect.getfile(select)))==NATIVE
    @functools.wraps(select)
    def capture(self,variants,*,bodies=None):
        if len(history)<3:
            return select(self,variants,bodies=bodies)
        def read(x):
            return wp.to_torch(x).cpu().clone()
        prior=read(self.shape_material_mu)
        old=read(self.body_variant)
        flags=select(self,variants,bodies=bodies)
        post=read(self.shape_material_mu)
        call=dict(stage=stage,variants=read(variants),before=prior,after=post,old=old,
                  indices=None if bodies is None else read(bodies),new=read(self.body_variant),
                  active=read(self._shape_variant_shape),materials=read(self._variant_shape_geometry['shape_material_mu']),
                  stack=[(Path(t.filename).name,t.lineno,t.function) for t in inspect.stack(context=0)[1:9]])
        path.append(call)
        print('MESH_CALL',stage,len(call['variants']),int((prior!=post).sum()),call['stack'][:3],flush=True)
        return flags
    nt.Model.select_body_variants=capture


def run(self,torch,TASKS,bank,output,seed):
    global stage
    import warp as wp
    from newton import ModelFlags
    env=self.env
    raw=env.unwrapped
    assert raw.num_envs==LANES and len(history)==3
    manager=raw.sim.backend_manager
    core=manager.backend
    rows=[current(raw,torch,'entry')]
    stage='ordinary'
    env.reset()
    rows.append(current(raw,torch,'ordinary'))
    groups=[k[1]['asset'] for k in history[:2]]
    assert groups==['held_asset','fixed_asset']
    def check(k):
        prior=history[k][1]
        asset=raw.scene[groups[k]]
        choose=asset.write_mesh_variant_to_sim
        assert digest(Path(inspect.getfile(choose)))==RIGID
        order=torch.arange(k,LANES,2,device=raw.device)
        kind=asset.mesh_variant_ids.torch[order].clone().int()
        choose(kind,order)
        core.notify_model_changes()
        assert torch.equal(kind,asset.mesh_variant_ids.torch[order])
    def refill(name):
        global stage
        stage=name
        mu=wp.to_torch(core.model.shape_material_mu)
        for j in (0,1):
            val=history[j][1]
            mu[val['map'].to(raw.device)]=val['selected'].to(raw.device)
        manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        core.notify_model_changes()
        rows.append(current(raw,torch,name))
    refill('refill')
    for j in (0,1):
        stage='same_'+groups[j]
        check(j)
        rows.append(current(raw,torch,stage))
    refill('before_restore')
    stage='restore'
    env.reset()
    rows.append(current(raw,torch,stage))
    print('MESH_END',len(path),len(rows),flush=True)
    with output.open('xb') as f:
        torch.save(dict(history=history,checkpoints=rows,calls=path,code=digest(Path(__file__)),
                        native=NATIVE,rigid=RIGID,observer=ORIGINAL),f)
    print('MECH_SAVED',os.environ['MECH_PHASE'],1,digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120mesh'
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
    assert digest(BASE/'matter_replay.py')==ORIGINAL
    code=program(base.read_text())
    needle="    return make(task, **kwargs)"
    assert code.count(needle)==1
    code=code.replace(needle,'        trace(cfg)\n'+needle)
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run,trace=trace))


if __name__=='__main__':
    main()

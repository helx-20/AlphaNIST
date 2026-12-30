"""Diagnostic only. Reuse the sealed five-bank evaluation and write to a separate directory."""
from pathlib import Path
import json,os,sys
import pose_replay as prev
from pose_replay import digest,EVAL,FIVE,SEEDS,COLS

ROOT=Path(__file__).resolve().parent
KEY='v797stepwise100'
MODEL='d35355ff1522dd6dc6f8c690a119bb4dc6b8e635cd55ece34c110612136bfa69'
SUMMARY='d28f21ab60e01394fbf21279fb1770d8373fbed332f01371984cc069e1b82907'
MODES=('policy','open','close')
PREVIOUS='2bc565e9f5c9c6be4ff9791e93deeccbcf42e1b24b7f35dbc534eeb9d3e81116'
AUX=tuple('dq_ratio_'+str(i+1) for i in range(7))+tuple('action_'+str(i+1) for i in range(8))
INITIAL=('x','y','z','roll','pitch','yaw','grasp_x','grasp_y','grasp_z','aperture','root_x','root_y','root_z')


def source(root,seed,card,mode):
    assert mode in MODES and card==1
    folder=root/'fiveBanks'/str(seed)
    model=root/'sevenScale97'/KEY/'model_100000.pt'
    manifest=Path('sevenScaleCheck97.json')
    assert digest(manifest)==SUMMARY==digest(ROOT/manifest)
    row=json.loads(manifest.read_bytes())['records'][SEEDS.index(seed)]
    assert row['seed']==seed and digest(folder/'bank.pt')==row['bank']
    assert digest(model)==row['models'][KEY]['sha']==MODEL and row['logs'][KEY]['gpu']==card
    assert digest(folder/(KEY+'.json'))==row['models'][KEY]['record']
    assert digest(ROOT/'evaluate.py')==EVAL and digest(ROOT/'five.py')==FIVE and digest(Path(prev.__file__))==PREVIOUS
    return folder,model,MODEL,row['models'][KEY]['record'],row['bank']


def before(env):
    import torch
    import isaaclab.utils.math as mu
    from isaaclab_tasks.contrib.nist.assembly_keypoints import PANDA_HAND
    var=env.event_manager.get_term_cfg('assembly_variants').func
    obj=env.scene['held_asset']
    robot=env.scene['robot']
    hand=robot.body_names.index('panda_hand')
    fingers=[i for i,k in enumerate(robot.joint_names) if k.startswith('panda_finger_joint')]
    offset=PANDA_HAND.gripper_center_grasp_point
    tensor=lambda v:torch.tensor(v,device=env.device).expand(env.num_envs,-1)
    ee=mu.combine_frame_transforms(robot.data.body_link_pos_w.torch[:,hand],robot.data.body_link_quat_w.torch[:,hand],
                                   tensor(offset.pos),tensor(offset.quat))
    grip=var.apply('held_grasp_point',obj)
    delta,_=mu.subtract_frame_transforms(*ee,*grip)
    rp,rq=mu.subtract_frame_transforms(*var.apply('assembled',env.scene['fixed_asset']),*var.apply('held_align',obj))
    euler=torch.stack([mu.wrap_to_pi(v) for v in mu.euler_xyz_from_quat(rq)],1)
    org=env.scene.env_origins
    arm=[robot.joint_names.index(f'panda_joint{i}') for i in range(1,8)]
    # The actuator materializes its soft limits during the first action.
    assert len(fingers)==2 and len(arm)==7
    p=torch.cat((rp,euler,delta,robot.data.joint_pos.torch[:,fingers].mean(1,keepdim=True),
                 obj.data.root_pos_w.torch-getattr(org,'torch',org)),1)
    assert p.shape==(2560,len(INITIAL)) and p.isfinite().all()
    return p,arm,None


class Observer(prev.Observer):
    def __init__(self,env,seed,mode):
        import torch
        self.mode=mode
        self.initial,self.arm,self.limit=before(env)
        super().__init__(env,seed)
        self.meta=torch.empty((375 if mode=='policy' else 1,2560,len(AUX)),device=env.device,dtype=torch.float32)

    def record(self,f,local,fail):
        import torch
        robot=self.env.scene['robot']
        active=robot.data.soft_joint_vel_limits.torch[:,self.arm]
        if self.i==0:
            assert (active>0).all() and active.isfinite().all(),active[0]
            self.limit=active.clone()
        else:
            torch._assert_async((active==self.limit).all(),'changed soft velocity limits')
        q=robot.data.joint_vel.torch[:,self.arm]/active
        self.meta[self.i].copy_(torch.cat((q,f['act']),1))
        return super().record(f,local,fail)

    def finish(self,row):
        import five,torch
        assert five.rates is self.handle and self.i==(375 if self.mode=='policy' else 1)
        five.rates=self.original
        assert row['seed']==self.seed and row['sha']==MODEL
        assert row['lane']==list(range(2560)) and row['excluded']==0
        length=torch.tensor(row['length'])
        used=torch.arange(self.i)[None,:]<length[:,None]
        data=self.frames[:self.i].transpose(0,1).cpu()[used].contiguous()
        aux=self.meta.transpose(0,1).cpu()[used].contiguous()
        assert data.isfinite().all() and aux.isfinite().all() and len(data)==len(aux)==int(length.sum())
        if self.mode!='policy':
            assert not aux[:,7:14].count_nonzero()
            assert (aux[:,14]==(1. if self.mode=='open' else -1.)).all()
        archive=dict(seed=self.seed,row=row,model=MODEL,cols=list(COLS),source=EVAL,prior=PREVIOUS,mode=self.mode,
                     initial=self.initial.cpu(),limits=self.limit.cpu(),init_schema=list(INITIAL),aux_schema=list(AUX),
                     frames=data,aux=aux,collector=digest(Path(__file__)))
        dest=Path(os.environ['POSE_DIR'])/f'{self.seed}.pt'
        with dest.open('xb') as stream:
            torch.save(archive,stream)
        print('CASE_BATCH',self.seed,len(data),digest(dest),flush=True)


def first_step(env,actor,cap,variant,seed,recorder):
    """Only a mechanical start check. Do not sample an action or pretend this is a full episode."""
    import torch,hashlib
    raw=env.unwrapped
    initial=variant.variant_ids.clone()
    assert recorder is None and raw.num_envs==2560
    obs=env.get_observations()
    h=hashlib.sha256()
    for key in sorted(obs):
        h.update(obs[key].cpu().contiguous().numpy().tobytes())
    flags=['solver_fault','abnormal','assembly_contact_force','oob','success','time_out']
    act=torch.zeros((2560,8),device=raw.device)
    mode=os.environ['CASE_MODE']
    assert mode in ('open','close')
    act[:,7]=1 if mode=='open' else -1
    torch.manual_seed(seed+50000)
    env.step(act)
    v=torch.stack([raw.termination_manager.get_term(k) for k in flags],1).bool()
    assert v.shape==(2560,6) and not v[:,0].any() and not v[:,-1].any()
    print('CASE_MECHANICAL',mode,seed,v.sum(0).tolist(),flush=True)
    return dict(seed=seed,model='no_policy',sha=MODEL,factor=None,initial=h.hexdigest(),names=list(variant.variant_names),
                excluded=0,flags=flags[1:],lane=list(range(2560)),task=initial.tolist(),length=[1]*2560,
                outcome=v[:,1:].int().tolist(),control=mode)


def program(src,mode):
    assert mode in MODES
    first='            row = trial(env, actor, cap, variant, trial_seed, recorder)'
    last="            result['trials'].append(row)"
    assert src.count(first)==src.count(last)==1
    use=first if mode=='policy' else first.replace('= trial(','= first_step(')
    src=src.replace(first,'            audit119 = Observer(raw, trial_seed, case_mode)\n'+use)
    src=src.replace(last,'            audit119.finish(row)\n'+last)
    return src


def replay():
    seed=int(os.environ['EVAL_SEED'])
    mode=os.environ['CASE_MODE']
    folder,model,want,_,bank=source(Path(os.environ['MIXED_BANK']).parents[2],seed,
                                   int(os.environ['CUDA_VISIBLE_DEVICES']),mode)
    assert folder/'bank.pt'==Path(os.environ['MIXED_BANK']) and bank==os.environ['BANK_SHA256']
    assert model==Path(os.environ['MODEL']) and os.environ['FIVE_QUICK']=='1'
    assert os.environ['FIVE_SECONDS']=='15' and os.environ['NIST_REWARD']=='five'
    out=Path(os.environ['RESULT'])
    new=Path(os.environ['POSE_DIR'])
    assert out.parent==new and not out.exists() and not new.exists()
    assert new.parent.name=='case119b'+mode and new.parent.parent==folder.parent.parent
    assert new.name==str(seed)
    base=ROOT/'evaluate.py'
    src=program(base.read_text(),mode)
    new.mkdir(parents=True,exist_ok=False)
    ns=dict(__name__='__main__',__file__=str(base),Observer=Observer,first_step=first_step,case_mode=mode)
    exec(compile(src,str(base),'exec'),ns)


if __name__=='__main__':
    if len(sys.argv)==1:
        replay()
    else:
        root,seed,card,mode=sys.argv[1:]
        print(*source(Path(root),int(seed),int(card),mode))

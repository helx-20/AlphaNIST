"""Read-only diagnostic of the frozen five-bank evaluation, no updates or input changes.
Record each physical post-action state during reward calculation, before auto-reset.
Run with the original evaluation environment and a fresh POSE_DIR and RESULT.
"""
from pathlib import Path
import os,hashlib,json

ROOT=Path(__file__).resolve().parent
EVAL='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'
FIVE='1a75d0a133a3388bd10d1d93137a938cc626eee2bc5ed8db22b3ae1942e76f4e'
KEY='v97lateback92'
MODEL='653b81dadd305a3fc7f6868856122c58413b4f9c21bfab19b460a6ea52b7af4c'
SUMMARY='d113ff003621230c75f534e7de59d1fc9b77087c9c14f4cfb3eeb3ca102691d0'
SEEDS=(8741,2454000,2454100,2454200,2454300)
BOARDS=(0,0,1,0,1)
COLS=('x','y','z','tilt','roll','pitch','yaw','pair_force','grasp_x','grasp_y','grasp_z',
      'aperture','root_x','root_y','root_z','tip_x','tip_y','tip_z','hand_x','hand_y','hand_z')


def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def source(root,seed,card):
    assert card==BOARDS[SEEDS.index(seed)]
    folder=root/'fiveBanks'/str(seed)
    model=root/'twinScale97'/KEY/'model_92000.pt'
    manifest=Path('twinScaleCheck97.json')
    assert digest(manifest)==SUMMARY
    row=json.loads(manifest.read_bytes())['records'][SEEDS.index(seed)]
    assert row['seed']==seed and digest(folder/'bank.pt')==row['bank']
    assert digest(model)==row['models'][KEY]['sha']==MODEL and row['logs'][KEY]['gpu']==card
    assert digest(folder/(KEY+'.json'))==row['models'][KEY]['record']
    assert digest(ROOT/'evaluate.py')==EVAL and digest(ROOT/'five.py')==FIVE
    return folder,model,MODEL,row['models'][KEY]['record'],row['bank']


class Observer:
    def __init__(self,env,seed):
        import torch
        import five
        assert digest(Path(five.__file__))==FIVE
        self.env=env
        self.seed=seed
        self.i=0
        self.original=five.rates
        self.frames=torch.empty((375,2560,len(COLS)),device=env.device,dtype=torch.float32)
        self.handle=self.record
        five.rates=self.handle

    def record(self,f,local,fail):
        import torch
        import isaaclab.utils.math as mu
        rate=self.original(f,local,fail)
        force=self.env.scene.sensors["assembly_contact"].data.force_matrix_w.torch
        peak=torch.linalg.norm(force,dim=-1).flatten(1).max(1)[0]
        angles=torch.stack([mu.wrap_to_pi(v) for v in mu.euler_xyz_from_quat(f['rel_quat'])],1)
        self.frames[self.i].copy_(torch.cat((f['rel_pos'],f['rel_tilt'][:,None],angles,peak[:,None],
            f['obj_in_ee'],f['grip_q'][:,None],f['obj_pos'],f['align_pos'],f['ee_pos']),1))
        self.i+=1
        return rate

    def finish(self,row):
        import torch
        import five
        assert five.rates is self.handle and self.i==375
        five.rates=self.original
        assert row['seed']==self.seed and row['sha']==MODEL
        assert row['lane']==list(range(2560)) and row['excluded']==0
        length=torch.tensor(row['length'])
        view=self.frames.transpose(0,1).cpu()
        used=torch.arange(375)[None,:]<length[:,None]
        data=view[used].contiguous()
        assert data.isfinite().all() and len(data)==length.sum().item()
        archive=dict(seed=self.seed,row=row,model=MODEL,cols=list(COLS),source=EVAL,
                     frames=data,collector=digest(Path(__file__)))
        dest=Path(os.environ['POSE_DIR'])/f'{self.seed}.pt'
        with dest.open('xb') as stream:
            torch.save(archive,stream)
        print('POSE_BATCH',self.seed,len(data),digest(dest),flush=True)


def replay():
    seed=int(os.environ['EVAL_SEED'])
    folder,model,want,_,bank=source(Path(os.environ['MIXED_BANK']).parents[2],seed,
                                   int(os.environ['CUDA_VISIBLE_DEVICES']))
    assert folder/'bank.pt'==Path(os.environ['MIXED_BANK']) and bank==os.environ['BANK_SHA256']
    assert model==Path(os.environ['MODEL']) and os.environ['FIVE_QUICK']=='1'
    assert os.environ['FIVE_SECONDS']=='15' and os.environ['NIST_REWARD']=='five'
    out=Path(os.environ['RESULT'])
    new=Path(os.environ['POSE_DIR'])
    assert out.parent==new and not out.exists() and not new.exists()
    assert new.parent.name=='pose104' and new.parent.parent==folder.parent.parent
    assert new.name==str(seed)
    base=ROOT/'evaluate.py'
    src=base.read_text()
    first='            row = trial(env, actor, cap, variant, trial_seed, recorder)'
    last="            result['trials'].append(row)"
    assert src.count(first)==src.count(last)==1
    src=src.replace(first,'            trace104 = Observer(raw, trial_seed)\n'+first)
    src=src.replace(last,'            trace104.finish(row)\n'+last)
    new.mkdir(parents=True,exist_ok=False)
    ns=dict(__name__='__main__',__file__=str(base),Observer=Observer)
    exec(compile(src,str(base),'exec'),ns)


if __name__=='__main__':
    import sys
    if len(sys.argv)==1:
        replay()
    else:
        root,seed,card=sys.argv[1:]
        print(*source(Path(root),int(seed),int(card)))

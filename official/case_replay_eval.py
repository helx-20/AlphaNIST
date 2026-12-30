"""Replay diagnostics on the five banks, retaining the exact recorder used on the training pool."""
from pathlib import Path
import os,sys
import case_replay
from case_replay import digest,MODEL,source,ROOT,Observer,program

# The first two pilots failed before recording a trial. Preserve the frozen reader used for training.
READER='48a28ea787bdade7f88f66342d941f4817196c9bd6b529e3a7b0646e184ffbd8'
assert digest(Path(case_replay.__file__))==READER

def first_step(env,actor,cap,variant,seed,recorder):
    """Only a mechanical start check. Do not sample an action or pretend this is a full episode."""
    import torch,hashlib
    raw=env.unwrapped
    initial=variant.variant_ids.clone()
    assert recorder is None and raw.num_envs==2560
    obs=env.get_observations()
    h=hashlib.sha256()
    for key in sorted(obs.keys()):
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
    assert new.parent.name=='case119c'+mode and new.parent.parent==folder.parent.parent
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

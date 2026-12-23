"""Frozen simulation only. Advance all lanes with identical policy noise across cases."""
import hashlib
import os
from pathlib import Path
import sys

import torch
from guard import execute,limits


MODELS=('plain55','fixed55','plain59','fixed59')
CASES=('full','repeat','release')
SOURCE='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'
BANK='3dab54f39b8247f86ef75a69f02b16b72c0799987c1f479ed7df41c41ce88f69'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def seed_for(batch,tick):
    assert 8741<=batch<8749 and 0<=tick<375
    return 5600000+512*(batch-8741)+tick


def apply(raw,bound,case):
    assert case in CASES and raw.shape[-1]==8
    a=execute(raw,bound)
    if case=='release':
        a[...,6]=raw[...,6]
    return a


def first(raw,length,bound):
    """One-based first possible difference, including the terminal action, zero if absent."""
    h,n,d=raw.shape
    assert d==8 and length.shape==(n,) and 0<length.min() and length.max()<=h
    j=torch.arange(1,h+1,device=raw.device)[:,None]
    change=(j<=length)&(raw[...,6].abs()>bound[6])
    found=change.to(torch.int32).argmax(0)+1
    return torch.where(change.any(0),found,0)


class Tape:
    def __init__(self,case,seed,path,n,device,cap):
        assert case in CASES and n==2560 and torch.device(device).type=='cuda'
        assert torch.cuda.current_device()==0 and torch.device(device).index in (None,0)
        assert torch.equal(cap,limits(device,.9))
        self.path=path/f'actions-{seed}.pt'
        self.case,self.seed,self.cap=case,seed,cap
        self.raw=torch.empty(375,n,8,device=device)
        self.noise=torch.empty_like(self.raw)
        self.tick=0

    def act(self,t,actor,obs):
        assert t==self.tick
        # The simulator's reset stream cannot shift future policy draws.
        with torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(seed_for(self.seed,t))
            a=actor(obs,stochastic_output=True)
        assert a.shape==self.raw.shape[1:] and a.dtype==torch.float32
        self.raw[t].copy_(a)
        self.noise[t].copy_((a-actor.output_mean)/actor.output_std)
        self.tick+=1
        return a

    def save(self,length,keep):
        assert self.tick==375 and keep.all()
        assert torch.isfinite(self.raw).all() and torch.isfinite(self.noise).all()
        f=first(self.raw,length,self.cap)
        with self.path.open('xb') as stream:
            torch.save(dict(raw=self.raw.cpu(),noise=self.noise.cpu(),bound=self.cap.cpu()),stream)
        return dict(case=self.case,actions=digest(self.path),first=f.cpu().tolist())


def build(src):
    """Use the exact evaluation reset and termination logic without changing its entry point."""
    assert digest(src)==SOURCE
    code=src.read_text()
    changes=[
        ("    torch.manual_seed(seed+50000)",
         "    assert env.clip_actions is None and int(env.max_episode_length)==375\n"
         "    tape=Tape(case,seed,output.parent,n,env.device,cap)\n    torch.manual_seed(seed+50000)"),
        ("        a = actor(obs, stochastic_output=True)","        a = tape.act(t,actor,obs)"),
        ("env.step(execute(a,cap))","env.step(apply(a,cap,case))"),
        ("    d['raw_over_09_10'] =", "    d['intervention']=tape.save(length,keep)\n    d['raw_over_09_10'] ="),
        ("        json.dump(result,f,allow_nan=False)",
         "        json.dump(dict(diagnostic=case,source=SOURCE,model_key=model_key,"
         "observations=result),f,allow_nan=False)")]
    for before,after in changes:
        assert code.count(before)==1
        code=code.replace(before,after)
    return compile(code,str(src)+'[joint7]','exec')


def setup(root,key,case):
    from five_banks import locate
    assert key in MODELS and case in CASES
    model,sha,log=locate('original',key)
    bank=root/'fiveBanks'/'8741'/'bank.pt'
    assert digest(bank)==BANK
    out=root/'jointReplay56'/key/case
    assert not out.exists()
    return model,sha,log,bank,out


if __name__=='__main__':
    if len(sys.argv)==4:
        print(*setup(Path(sys.argv[1]),*sys.argv[2:]))
    else:
        assert len(sys.argv)==1
        model_key,case=os.environ['J7_MODEL'],os.environ['J7_CASE']
        assert model_key in MODELS and case in CASES
        out=Path(os.environ['RESULT'])
        assert out.parts[-4:]==('jointReplay56',model_key,case,'observations.json')
        assert not any(os.getenv(q) for q in ('CAPTURE_DIR','RESET_TRIAL','REPEAT_SOURCE','NIST_ACTION_TAIL','NIST_VALUE_AUDIT'))
        assert [os.environ[k] for k in ('NIST_REWARD','NIST_CAP','FIVE_QUICK','FIVE_SECONDS','EVAL_SEED','LANES')]==[
                'five','0.9','1','15','8741','2560']
        assert digest(Path(os.environ['MIXED_BANK']))==BANK==os.environ['BANK_SHA256']
        assert digest(Path(os.environ['MODEL']))==os.environ['J7_SHA']
        exec(build(Path(__file__).with_name('evaluate.py')),globals())

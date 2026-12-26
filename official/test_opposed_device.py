"""Exercise the paired sampler with the real SimBa actor and RSL-RL on a single CUDA device."""
import sys,json
from pathlib import Path
from types import SimpleNamespace
import torch

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.storage.rollout_storage import RolloutStorage
from actor_audit import inputs,network
from dose_source import BASE
from state_risk import load,digest
from opposed_panel import originals,label
from opposed_noise import Coupling,state


class ZeroValue:
    def get_hidden_state(self):
        return None

    def __call__(self,x):
        return x['policy'][:,:1]*0


@torch.inference_mode()
def verify(root):
    torch.set_num_threads(2)
    torch.manual_seed(769106)
    device=torch.device('cuda:0')
    torch.backends.cuda.matmul.allow_tf32=True
    n=4096
    obs,mask,refs=inputs(root,BASE)
    obs=obs[mask['uniform']][:n]
    model=network(obs)
    data=originals()
    f=root/'transport50/review/renew76sprint/73000/growtree_five_4096_0/model_73000.pt'
    assert digest(f)==data['training'][label('sprint',73)]['sha']
    model.load_state_dict(load(f)['actor_state_dict'],strict=True)
    batch=obs.to(device)
    actor=model.to(device)
    storage=RolloutStorage('rl',n,32,batch,[8],device)
    alg=SimpleNamespace(actor=actor,critic=ZeroValue(),transition=RolloutStorage.Transition())
    paired=Coupling(n,64,device)
    lanes=torch.arange(n,device=device)
    roots=lanes.clone()
    age=lanes*0
    flags=torch.zeros(n,dtype=torch.bool,device=device)
    count=0
    gen=torch.Generator(device=device)
    zero=torch.zeros((n,8),device=device)
    ones=torch.ones_like(zero)
    for t in range(64):
        if t in (8,32):
            left=0 if t==8 else 500
            src=lanes[left:left+40]
            dst=lanes[100:140] if t==8 else lanes[100:180:2]
            roots[dst]=roots[src]
            age[dst]=age[src]
            paired.bind(t,src,dst)
        before=state(device)
        raw=PPO.act(alg,batch).clone()
        after=state(device)
        torch.cuda.set_rng_state(before,device)
        transformed=paired.act(t,alg,lambda x:PPO.act(alg,x),batch,roots,age)
        assert torch.equal(state(device),after)
        changed=(raw!=transformed).any(dim=1)
        # Rebuild the direction with the designed lane numbers only.
        oracle=flags.clone()
        index=lanes.clone()
        if 8<=t<32:
            oracle[100:140]=True
            index[100:140]=lanes[:40]
        if t>=32:
            oracle[101:140:2]=True
            index[101:140:2]=lanes[1:40:2]
        if 32<=t<47:
            oracle[100:180:2]=True
            index[100:180:2]=lanes[500:540]
        assert torch.equal(changed,oracle) and torch.equal(oracle,paired.copy)
        # A within-mask source permutation would also preserve the count.
        eps=torch.normal(zero,ones,generator=gen.set_state(before))
        assert torch.equal(gen.get_state(),after)
        mu,sd=alg.transition.distribution_params
        assert torch.equal(raw,mu+sd*eps)
        eps[oracle]=-eps[index[oracle]]
        assert torch.equal(transformed,mu+sd*eps)
        count+=int(changed.sum())
        done=flags.clone()
        if t==31:
            done[100:140:2]=True
        if t==46:
            done[500:540]=True
        if t==63:
            done[1:40:2]=True
        alg.transition.rewards=flags.float()
        alg.transition.dones=done
        storage.add_transition(alg.transition)
        alg.transition.clear()
        paired.release(t+1,done)
        age+=1
        age[done]=0
        roots[done]=lanes[done]+n*(t+1)
        if (t+1)%32==0:
            paired.check_storage(t+1,storage)
            storage.clear()
    out=paired.data()
    z=out['ledger']
    assert count==40*24+20*32+40*15==int(z[:,1].sum())
    assert int(z[:,7].sum())==20 and int(z[-1,6])==0
    assert int(z[:,0].sum())==int(z[:,5].sum())==80
    return dict(checkpoint=digest(f),inputs=refs,version=str(torch.__version__),cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0),model='sprint73',steps=64,lanes=n,distinct_pairs=80,
                changed=count,error=out['error'],samples=len(out['samples']),carried=int(z[:,7].sum()))


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1])),allow_nan=False,indent=2))

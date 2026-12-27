"""Rebuild the fixed 72k policy and feedback from saved pre-action observations."""
from pathlib import Path
import os
import torch
from tensordict import TensorDict
from aim_live import BASE,BUNDLE,networks,fixed,feedback


@torch.inference_mode()
def replay(adv,device,path,ranker,model):
    assert adv['base']==BASE and adv['bundle']==BUNDLE
    nets=networks(path,device)
    assert torch.equal(nets[2].cpu(),adv['sd'])
    dev=torch.device(device)
    saved=torch.cuda.get_rng_state(dev) if dev.type=='cuda' else torch.get_rng_state()
    checked=0
    fields=('x','value','hazard','b')
    for ex in adv['examples']:
        r=ex['items'][0]
        assert r['tick']==32*ex['index'] and r['policy'].shape==(128,150)
        def pad(z):
            return z.to(dev).repeat((32,)+(1,)*(z.ndim-1))
        obs=TensorDict({k:pad(r[k]) for k in ('policy','perception')},batch_size=[4096])
        x,s,value,risk,b=fixed(nets,ranker,model,obs,pad(r['age']),pad(r['task']))
        for k,y in zip(fields,(x,value,risk,b),strict=True):
            torch.testing.assert_close(y[:128].cpu(),r[k],atol=0.,rtol=0.,msg=lambda msg:k+' '+msg)
        v,_,u,diag=feedback(adv['tag'],pad(r['mu']),pad(r['sd']),x,s,b)
        for k,y in (('v',v),('u',u),('diag',diag)):
            torch.testing.assert_close(y[:128].cpu(),r[k],atol=0.,rtol=0.,msg=lambda msg:k+' '+msg)
        checked+=128
    after=torch.cuda.get_rng_state(dev) if dev.type=='cuda' else torch.get_rng_state()
    assert torch.equal(saved,after) and checked>0
    return checked


def audit(path,device,ranker,model,tag,seed):
    from state_risk import load,digest
    d=load(path)
    assert d['seed']==seed and d['advice']['tag']==tag
    checked=replay(d['advice'],device,Path(os.environ['NIST_AIM_INITIAL']),ranker,model)
    print('REPLAY_FIXED',seed,checked,tag,digest(path))

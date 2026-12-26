"""Isolate world offsets in the independent eight-step replica check. No endpoint or PPO."""
import os
from hashlib import sha256
from pathlib import Path
import sys


def measured(runner,trial):
    import torch
    import warp as wp
    from action_match import measure
    raw=runner.env.unwrapped
    origins=raw.scene.env_origins
    assert origins.shape==(4096,3) and not torch.count_nonzero(origins)
    model=raw.sim.backend_manager.backend.model
    for name in ('shape_world','body_world'):
        w=wp.to_torch(getattr(model,name))
        count=torch.bincount(w[w>=0].long())
        assert len(count)==4096 and count[0]>0 and torch.all(count==count[0])
    print('LOCAL_CHECK',4096,flush=True)
    return measure(runner,trial)



def local_scores(raw,root,seed,trial,x,y,env,acc,net,cause,summary):
    """The archived proposal stays fixed. This experiment changes spatial coordinates."""
    import json
    import torch
    from risk_start import probe
    assert not torch.count_nonzero(env.unwrapped.scene.env_origins)
    path=raw.location(root)/'reference.pt'
    stamp=os.environ['NIST_POOL_REFERENCE']
    assert raw.digest(path)==stamp
    ref=raw.load(path)
    assert ref['bank']==raw.BANK and ref['model']==raw.SAFETY
    assert torch.equal(ref['scores'],raw.average(*ref['predictions']))
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        state=acc._sampler._rng.numpy().copy()
        features=[]
        probe(env,acc,net,features)
        assert (state==acc._sampler._rng.numpy()).all()
    again=torch.cat(features)
    result=raw.predictions(again,cause,summary)
    err=float((y-result).abs().max())
    assert err<=1.e-4,('local origin repeat probe',err)
    baseline=ref['predictions'][trial.seeds.index(seed)]
    delta=(baseline-y).abs().amax(1)
    row=dict(seed=seed,n=len(delta),reference=stamp,repeated=err,changed=int((delta>1.e-4).sum()),
             median=float(delta.median()),maximum=float(delta.max()),model=raw.SAFETY,
             current=raw.fingerprint([y]),repeat=raw.fingerprint([result]))
    dest=Path(os.environ['NIST_TARGET_DIR'])/f'local-{seed}.json'
    with dest.open('x') as f:
        json.dump(row,f,sort_keys=True,allow_nan=False)
    print('LOCAL_SCORES',seed,err,row['maximum'],row['changed'],flush=True)
    return ref['scores'],stamp,err


def local_enable(*args,**kwargs):
    """Use a private compiled copy only for the no-learning, no-endpoint check."""
    import pool_runtime as raw
    src=Path(raw.__file__).read_bytes()
    assert sha256(src).hexdigest()=='d35d997059112a1d3773cf3192e38f5d1f075f602425ce0465e1f9b832a72f83'
    target='_,stamp,error=fixed_scores(root,target.seed,trial,x,y)'
    value='_,stamp,error=local_scores(raw,root,target.seed,trial,x,y,env,a,net,cause,summary)'
    text=src.decode()
    assert text.count(target)==1
    code=compile(text.replace(target,value),str(raw.__file__),'exec')
    scope=dict(raw=raw,local_scores=local_scores,__name__='local_diag')
    exec(code,scope)
    # Preserve the concrete classes checked by the original loader.
    scope['PoolTarget']=raw.PoolTarget
    return scope['enable'](*args,**kwargs)


def build(body):
    before='    finish = install(self, factor)\n    original(self, **kwargs)\n    finish()'
    params="        params = kwargs['cfg'].events.reset_strategies.params"
    assert body.count(before)==1 and body.count(params)==1
    code=body.replace(before,'    from action_origin import measured\n    measured(self,trial)')
    insert=("        assert kwargs['cfg'].scene.env_spacing==2.0\n"
            "        kwargs['cfg'].scene.env_spacing=0.0\n")
    token='        from pool_runtime import enable'
    assert code.count(token)==1
    return code.replace(params,insert+params).replace(token,'        from action_origin import local_enable as enable')


if __name__=='__main__':
    fp=Path(os.environ['A'])/'train.py'
    sys.argv[0]=str(fp)
    exec(compile(build(fp.read_text()),str(fp),'exec'),dict(__name__='__main__',__file__=str(fp)))

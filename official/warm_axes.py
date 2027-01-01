"""Resolve motion on fixed inputs by raw and initial-spread-scaled coordinates."""
import sys,json
from pathlib import Path
import torch
from warm_motion import ARMS, inputs, BASE, network, inference, load, digest


def axes(old,new):
    a,u=old
    b,v=new
    assert a.shape==b.shape==(9600,8) and u.shape==v.shape==(8,)
    delta=(b-a)[:,:7]
    assert torch.isfinite(delta).all() and min(u)>0 and min(v)>0
    rms=delta.square().mean(0).sqrt()
    s=rms/u[:7]
    noise=v[:7]-u[:7]
    def share(x):
        return float(x[3].square()/x.square().sum())
    return dict(rms=rms.tolist(),relative=s.tolist(),raw4=share(rms),scaled4=share(s),
                raw_rms=float(rms.square().mean().sqrt()),scaled_rms=float(s.square().mean().sqrt()),
                noise_rms=float(noise.square().mean().sqrt()),sd=v.tolist())


def compare(root,archive,upto):
    torch.manual_seed(135246)
    obs,mask,a=inputs(root,BASE)
    model=network(obs)
    release={}
    for step in range(1000,upto+1,1000):
        path=archive/f'policyWarm{step}135.json'
        check=json.loads(path.read_bytes())
        assert check['probe']==a
        out={}
        for label,b,r,source,age,sha in ARMS:
            f,rec=source.source(root,label)
            assert rec['age']==age and digest(f)==rec['sha']==sha
            pick=mask['uniform']
            def calc(file):
                y,v=inference(model,obs,load(file)['actor_state_dict'])
                return y[pick],v
            x=calc(f)
            p=check['panels'][label]
            assert p['sha']==sha and x[1].tolist()==p['source_std']
            for k in (b,r):
                info=p['arms'][k]
                q=root/'clean132'/'models'/(info['sha']+'.pt')
                assert digest(q)==info['sha']
                z=axes(x,calc(q))
                assert abs(z['scaled_rms']-info['changes']['uniform']['mean_rms'])<1.e-10
                out[k]=dict(sha=info['sha'],**z)
        release[step]=dict(record=digest(path),rows=out)
    return release


if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.inference_mode():
        print(json.dumps(compare(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])),indent=2,allow_nan=False))

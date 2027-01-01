"""Read-only decomposition for eight standard deviation parameters. See SIX_NOISE_PLAN_CN.md."""
import numpy as np
import torch
from six_select import ARMS

BETA=.006
OFFSET=622976


@torch.no_grad()
def record(bank,ids,probs,rows,sigma):
    """Rows are evaluated on CPU only after the common, isolated PPO replays have finished."""
    act,mu,sd=(bank[k] for k in ('actions','parm_0','parm_1'))
    assert act.shape==mu.shape==sd.shape and act.ndim==3 and act.shape[-1]==8
    assert sigma.shape==(8,) and torch.equal(sd,sigma.expand_as(sd)) and (sigma>0).all()
    a=(bank['returns']-bank['values']).squeeze(-1).double()
    w=bank['weights'].double()
    assert a.shape==act.shape[:2]==w.shape and (w>0).all()
    # Compute in float64 to compare independently to the native float32 backwards.
    t=((act.double()-mu.double())/sd.double()).square()-1
    assert torch.isfinite(t).all() and a.device.type=='cpu'
    m=float(a.mean())
    s=float(a.std())+1e-8
    total=w.sum()
    full=(w[...,None]*((a-m)[...,None]*t/s+BETA)).sum((0,1))/total
    output={}
    for k in ARMS:
        j=ids[k]
        q=torch.from_numpy(probs[k][j])
        offset=a[j]
        noise=t[j]
        exact=w[j]*(.25/q[:,None])
        sample=exact.float().double()
        z=rows[k]['gradient']
        assert abs(float(sample.sum())-z['mass'])<1.e-6 and len(j)*4==len(a)
        obs=z['mean']
        scale=z['std']+1.e-8
        def value(weight,center,denom):
            return (weight[...,None]*((offset-center)[...,None]*noise/denom+BETA)).sum((0,1))
        fixed=value(exact,m,s)/(total/4)
        dd=sample.sum()
        native=value(sample,m,s)/dd
        mean=value(sample,obs,s)/dd
        spread=value(sample,m,scale)/dd
        final=value(sample,obs,scale)/dd
        terms=torch.stack((fixed-full,native-fixed,(mean-native+final-spread)/2,
                           (spread-native+final-mean)/2,final))
        assert torch.isfinite(terms).all()
        torch.testing.assert_close(terms[:4].sum(0)+full,final,rtol=1.e-11,atol=1.e-13)
        output[k]=terms.tolist()
    return dict(sd=sigma.double().tolist(),full=full.tolist(),arms=output)


def verify(pools,x,off=OFFSET):
    assert len(pools)==2 and off==OFFSET and x.shape[0:2]==(3,6) and x.shape[-1]>=off+8
    std=np.asarray(pools[0]['noise']['sd'])
    assert std.shape==(8,) and np.all(std>0) and np.array_equal(std,pools[1]['noise']['sd'])
    parts=[]
    for p in pools:
        z=p['noise']
        assert set(z['arms'])==set(ARMS)
        y=np.asarray([z['arms'][k] for k in ARMS])
        assert y.shape==(6,5,8) and np.isfinite(y).all()
        np.testing.assert_allclose(y[:,:4].sum(1)+np.array(z['full']),y[:,4],atol=1e-12,rtol=1e-10)
        parts.append(y)
    m=np.mean(parts,axis=0)
    grad=-x[0,:,off:off+8].numpy()*std
    move=x[2,:,off:off+8].numpy()/std
    err=float(np.max(np.abs(grad-m[:,4])))
    assert err<3e-6 and np.isfinite(move).all(),err
    return dict(gap=err,grad=grad.tolist(),move=move.tolist())

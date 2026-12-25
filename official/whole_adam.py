"""CPU diagnostics on saved, paired full-batch gradients. No model writes."""
from dataclasses import dataclass
import math
import torch

POLICY='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
DIM=1749136
TRANSFORMS=('clipped','linear','unclipped')
LR=5.0625003495952114e-05
STEP=1440020


@dataclass
class Adam:
    m:torch.Tensor
    v:torch.Tensor
    lr:float
    step:int
    names:tuple
    shapes:tuple
    b1:float=.9
    b2:float=.999
    eps:float=1.e-8

    def __post_init__(self):
        assert self.m.dtype==self.v.dtype==torch.double and self.m.ndim==1 and self.v.shape==self.m.shape
        assert self.m.device.type==self.v.device.type=='cpu'
        assert torch.isfinite(self.m).all() and torch.isfinite(self.v).all() and self.v.min()>=0
        assert 0<self.lr<1 and isinstance(self.step,int) and self.step>=1 and self.eps>0
        assert 0<self.b1<1 and 0<self.b2<1
        assert len(self.shapes)==len(self.names)==len(set(self.names))>0
        assert sum(math.prod(v) for v in self.shapes)==self.m.numel()

    def transform(self,x,pos,stop):
        """Two-decay bias correction at the next step. x has already been clipped if needed."""
        assert x.dtype==torch.double and x.shape[-1]==stop-pos and 0<=pos<stop<=len(self.m)
        m0=self.b1*self.m[pos:stop]
        v0=self.b2*self.v[pos:stop]
        lr=-self.lr/(1.-self.b1**(self.step+1))
        scale=1.-self.b2**(self.step+1)
        d0=(v0/scale).sqrt()+self.eps
        dv=(1.-self.b2)*x.square()/scale
        d1=(v0/scale+dv).sqrt()+self.eps
        inc=(1.-self.b1)*x
        # Difference of square roots by rationalization. Prevent 0/0 in inactive coordinates.
        upper=(v0/scale+dv).sqrt()+(v0/scale).sqrt()
        delta=dv/upper.masked_fill(upper==0,1.)
        full=lr*(inc-m0*(delta/d0))/d1
        linear=lr*inc/d0
        return full,linear

    def reference(self,g,clip):
        """Run torch Adam from zero-valued parameters so increment rounding is not from subtracting weights."""
        assert g.ndim==1 and len(g)==len(self.m) and g.dtype==torch.double
        sizes=[math.prod(s) for s in self.shapes]
        def split(t):
            return [x.reshape(s).clone() for x,s in zip(t.split(sizes),self.shapes,strict=True)]
        def one(a):
            params=[torch.nn.Parameter(torch.zeros(s,dtype=torch.double)) for s in self.shapes]
            alg=torch.optim.Adam(params,lr=self.lr,betas=(self.b1,self.b2),eps=self.eps,foreach=False)
            for p,m,v,x in zip(params,split(self.m),split(self.v),split(a),strict=True):
                alg.state[p]=dict(step=torch.tensor(float(self.step)),exp_avg=m,exp_avg_sq=v)
                p.grad=x
            if clip:
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            alg.step()
            assert all(alg.state[p]['step'].item()==self.step+1 for p in params)
            return torch.cat([p.detach().flatten() for p in params])
        true=one(g)-one(torch.zeros_like(g))
        scale=min(1.,1./(g.norm().item()+1.e-6)) if clip else 1.
        trial=self.transform(g*scale,0,len(g))[0]
        errors={}
        for name,r,y in zip(self.names,split(true),split(trial),strict=True):
            torch.testing.assert_close(y,r,rtol=1.e-9,atol=5.e-15)
            errors[name]=float((y-r).abs().max())
        return errors


def extract(checkpoint,*,lr=LR,step=STEP):
    actor=checkpoint['actor_state_dict']
    keys=tuple(actor)
    assert keys[:4]==('obs_normalizer._mean','obs_normalizer._var','obs_normalizer._std','obs_normalizer.count')
    names=keys[4:]
    groups=('encoders.perception.mlp.0','encoders.perception.mlp.2','mlp.0',
            'mlp.1.pre_norm','mlp.1.layers.0','mlp.1.layers.2','mlp.2.pre_norm',
            'mlp.2.layers.0','mlp.2.layers.2','mlp.3','mlp.4')
    ps=[m+'.'+k for m in groups for k in ('weight','bias')]
    ps.insert(4,'distribution.std_param')
    assert tuple(ps)==names
    opt=checkpoint['optimizer_state_dict']
    group,=opt['param_groups']
    assert group['params']==list(range(45)) and group['betas']==(.9,.999)
    assert group['lr']==lr and group['eps']==1.e-8 and group['weight_decay']==0
    assert not any(group.get(k,False) for k in ('amsgrad','maximize','decoupled_weight_decay'))
    moments=opt['state']
    assert set(moments)==set(range(45))
    assert all(x['step'].item()==step for x in moments.values())
    for i,k in enumerate(names):
        d=moments[i]
        assert d['exp_avg'].shape==d['exp_avg_sq'].shape==actor[k].shape
        assert d['exp_avg'].dtype==d['exp_avg_sq'].dtype==actor[k].dtype==torch.float32
    def vector(key):
        x=torch.cat([moments[i][key].flatten() for i in range(len(names))]).double()
        assert x.numel()==DIM
        return x
    return Adam(vector('exp_avg'),vector('exp_avg_sq'),lr,step,names,tuple(actor[k].shape for k in names))


def transformed_gram(cube,state,width=16384):
    assert cube.ndim==3 and torch.isfinite(cube).all() and cube.device.type=='cpu'
    h,n,d=cube.shape
    assert d==state.m.numel() and width>0
    z=cube.flatten(0,1)
    norms=torch.linalg.vector_norm(z,dim=1,dtype=torch.double)
    assert norms.isfinite().all()
    scales=(1./(norms+1.e-6)).clamp(max=1.)
    results={m:torch.zeros(h*n,h*n,dtype=torch.double) for m in TRANSFORMS}
    for i in range(0,d,width):
        end=min(d,i+width)
        x=z[:,i:end].double()
        full,linear=state.transform(x*scales[:,None],i,end)
        for name,y in [('clipped',full),('linear',linear)]:
            results[name].addmm_(y,y.T)
        if (scales<1.).any():
            raw=state.transform(x,i,end)[0]
            results['unclipped'].addmm_(raw,raw.T)
    if not (scales<1.).any():
        results['unclipped']=results['clipped']
    assert all(x.isfinite().all() for x in results.values())
    return {m:y.view(h,n,h,n).numpy() for m,y in results.items()},norms.view(h,n).tolist()

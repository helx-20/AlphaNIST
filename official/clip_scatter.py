"""Per-clip Gram matrices from stored observations, actions and advantages. No resampling."""
from pathlib import Path
import sys

import numpy as np
import torch
from energy_feature import Power, noise
from energy_select import control
from balance_pool import staged, partitions


@torch.no_grad()
def dots(x):
    x=x.double()
    return x@x.transpose(-1,-2)


@torch.no_grad()
def kernel(terms,ds):
    """Inner product of every two row scores in a column. Include all trainable weights."""
    k=dots(ds)
    for linear,x,dy in terms:
        if linear:
            k+=(1+dots(x))*dots(dy)
        else:
            k+=dots(x.double()*dy.double())+dots(dy)
    assert torch.isfinite(k).all()
    return k


@torch.no_grad()
def compress(kernel,ds,h,adv,w):
    """Columns are w times normalized-advantage score, score and scaled entropy derivative."""
    n,t=adv.shape
    assert ds.shape[:2]==(n,t) and w.shape==adv.shape and kernel.shape==(n,t,t)
    z=torch.stack((adv*w,w),-1)
    k=kernel.double()
    assert w.dtype==adv.dtype==torch.double
    hs=ds.double()@h.double()
    hh=h.double()@h.double()
    gram=torch.empty(n,3,3,device=k.device,dtype=torch.double)
    total=torch.empty_like(gram)
    kt=k.diagonal(dim1=1,dim2=2)
    gram[:,:2,:2]=z.transpose(1,2)@(z*kt[:,:,None])
    total[:,:2,:2]=z.transpose(1,2)@k@z
    gram[:,:2,2]=gram[:,2,:2]=(z*(w*hs)[:,:,None]).sum(1)
    total[:,:2,2]=total[:,2,:2]=(z*hs[:,:,None]).sum(1)*w.sum(1)[:,None]
    gram[:,2,2]=hh*w.square().sum(1)
    total[:,2,2]=hh*w.sum(1).square()
    return gram,gram-total/t


class Trace(Power):
    @torch.no_grad()
    def matrices(self,actor,obs,actions,ref,weight,advantage):
        params={p for p in actor.parameters() if p.requires_grad}
        assert params=={self.std,*(p for m in self.affine for p in [m.weight,m.bias])}
        n,t=advantage.shape
        assert len(obs)==t and n==actions.shape[1]
        assert not self.handles and not self.parts
        self.handles=[m.register_forward_hook(self.save) for m in self.affine]
        cache={m:([],[]) for m in self.affine}
        scale=[]
        precision=torch.get_float32_matmul_precision()
        try:
            for i in range(t):
                with torch.enable_grad():
                    actor(obs[i],stochastic_output=True)
                    ll=actor.get_output_log_prob(actions[i]).flatten()
                    assert torch.equal(ll.detach(),ref[i].flatten())
                    # Preserve the actual rollout forward pass. Use FP32 for the score derivative.
                    torch.set_float32_matmul_precision('highest')
                    dy=torch.autograd.grad(ll.sum(),[self.parts[m][1] for m in self.affine])
                    torch.set_float32_matmul_precision(precision)
                for m,g in zip(self.affine,dy,strict=True):
                    x=self.parts[m][0]
                    if m in self.norms:
                        x=torch.nn.functional.layer_norm(x,m.normalized_shape,None,None,m.eps)
                    cache[m][0].append(x)
                    cache[m][1].append(g)
                self.parts.clear()
                std=actor.output_std.detach()
                assert (std==self.std.detach()).all()
                eps=(actions[i]-actor.output_mean.detach())/std
                scale.append((eps.square()-1)/std)
            ds=torch.stack(scale,1)
            del scale
            def layers():
                for m in self.affine:
                    x,g=cache.pop(m)
                    yield m in self.layers,torch.stack(x,1),torch.stack(g,1)
            k=kernel(layers(),ds)
            h=.006/self.std.detach().double()
            return compress(k,ds,h,advantage,weight)
        finally:
            torch.set_float32_matmul_precision(precision)
            for handle in self.handles:
                handle.remove()
            self.parts.clear()
            self.handles=[]


def actor_net(obs):
    from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
    enc=dict(perception=dict(class_name='isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder',
                             output_dim=128,hidden_dims=[256],activation='elu',last_activation='elu'))
    cfg=dict(class_name='GaussianDistribution',std_type='scalar',init_std=1.)
    return SimBaModel(obs[:2],dict(actor=['policy','perception']),'actor',8,activation='swish',
                      obs_normalization=True,encoder_cfg=enc,distribution_cfg=cfg).train()


@torch.no_grad()
def measure(file,model,index):
    from types import SimpleNamespace
    from tensordict import TensorDict
    from state_risk import load,digest
    START='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
    raw=torch.load(file,map_location='cpu',mmap=True,weights_only=True)
    assert raw['source']=='dev_only' and raw['meta']['index']==index and raw['actor']==START==digest(model)
    x=raw['bank']
    obs=TensorDict({k:x['obs_'+k][:2,0] for k in ('policy','perception')},batch_size=2)
    actor=actor_net(obs)
    actor.load_state_dict(load(model)['actor_state_dict'],strict=True)
    actor.cuda()
    meter=Trace(actor)
    alg=SimpleNamespace(actor=actor,entropy_coef=.006)
    a=(x['returns']-x['values']).squeeze(-1).double()
    w=x['weights'].double()
    b=raw['aux'].double()
    torch.testing.assert_close(b[:,:3],torch.stack((w.sum(1),a.sum(1),a.square().sum(1)),dim=1))
    assert a.shape==w.shape==(16384,32)
    center=a.mean()
    sigma=a.std(correction=0)
    mass=w.mean()
    feat,r=staged(raw['z'],b)
    ids=partitions(feat,r,raw['meta']['seed']+10)[0]['balance']
    g=[]
    noise_c=[]
    gram=[]
    head=[]
    direct=[]
    for j in range(4):
        s=slice(j*4096,(j+1)*4096)
        def field(k):
            return x[k][s].transpose(0,1).contiguous().cuda()
        y=TensorDict({k:field('obs_'+k) for k in ('policy','perception')},batch_size=[32,4096])
        action=field('actions')
        ref=field('actions_log_prob')
        values=field('values')
        returns=field('returns')
        adv=returns-values
        weight=field('weights')
        draw=SimpleNamespace(cursor=32,loss=True,weights=weight)
        pool=SimpleNamespace(n=4096,t=32)
        st=SimpleNamespace(step=32,observations=y,actions=action,actions_log_prob=ref,
                           advantages=(adv-adv.mean())/(adv.std()+1.e-8),values=values,returns=returns)
        alg.storage=st
        torch.cuda.manual_seed(1000000000+raw['meta']['seed']+2*j)
        gi,energy,_,_=meter.read(alg,draw,pool,False)
        g.append(gi.double().cpu())
        noise_c.append(noise(gi,energy,32)['shuffle'])
        r0,r1=meter.matrices(actor,y,action,ref,(w[s]/mass).cuda(),((a[s]-center)/sigma).cuda())
        gram.append(r1.cpu())
        head.append(r0.cpu())
        den=adv.std().double().cpu()+1.e-8
        v=torch.stack([sigma/den,(center-adv.mean().double().cpu())/den,torch.tensor(1.)])*(mass/w[s].mean())
        predicted=v@r0.cpu()@v
        direct.append([float(predicted.sum()/energy.sum()-1),float((predicted/energy-1).abs().max())])
    assert not meter.handles
    g=torch.stack(g)
    young=control(b.numpy(),32)
    caps=np.maximum(1.,abs(young[ids].sum(1)).max(0))
    return dict(index=index,model=START,source=digest(file),scale=float(sigma),mass=float(mass),
                limits=caps[:3],denominator=np.array(direct),rows=torch.cat(head).numpy(),
                gram=torch.cat(gram).numpy(),average=g.mean(0),within=float((g-g.mean(0)).square().sum(1).mean()),
                shuffle=float(np.mean(noise_c)))


if __name__=='__main__':
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32=True
    root,model,out,start,stop=sys.argv[1:]
    for i in range(int(start),int(stop)):
        assert 980700<=i<=980705
        d=measure(Path(root)/f'probe-{i}.pt',Path(model),i)
        print(i,d['within'],d['shuffle'],d['denominator'].max(0),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
        with (Path(out)/f'scatter-{i}.pt').open('xb') as f:
            torch.save({k:torch.from_numpy(v) if isinstance(v,np.ndarray) else v for k,v in d.items()},f)

"""Recheck both independent first actions on the collection cards and at collection width."""
from pathlib import Path
import sys,os,json
import numpy as np
import torch
from tensordict import TensorDict
from freeze_report import sha,POLICY
from sibling_gradient import network,RESIDUAL,BASE,grams
from sibling_residual import iterate
from sibling_analysis import measure
from cycle_analysis import HEAD


def layout(src,dst,n=4096):
    """Copy untouched observations to both original indices; no added rows contribute."""
    assert src.shape==dst.shape and src.ndim==1 and src.dtype==dst.dtype==torch.int64
    loc=torch.stack((src,dst),1)
    assert loc.min()>=0 and loc.max()<n and len(loc.flatten().unique())==loc.numel()
    obs_index=torch.zeros(n,dtype=torch.long,device=src.device)
    obs_index[loc]=torch.arange(len(src),device=src.device)[:,None].expand(-1,2)
    return loc,obs_index


def full(net,x,info,device):
    obs=TensorDict({k:v.to(device) for k,v in info['observed'].items()},batch_size=[len(x)])
    s,d=(info[k].to(device) for k in ('src','dst'))
    ix,idx=layout(s,d)
    mu=net(obs[idx])
    sd=net.distribution.std_param
    old,sig=(v.to(device) for v in info['dist'])
    assert mu.shape==(4096,8) and torch.equal(sig,sd[None,None].expand_as(sig))
    delta=(mu[ix]-old).abs()
    assert delta.max()<=1.e-5,delta.max().item()
    acts=info['actions'].to(device)
    adv=info['adv'].to(device)
    np.testing.assert_array_equal(x[:,:2],ix.cpu().numpy())
    assert np.all(x[:,8:12].sum(0)==24)
    selected=torch.tensor(x[:,8:12],device=device,dtype=torch.float32)
    weights=torch.tensor(x[:,3],device=device,dtype=adv.dtype)/2.
    base=weights[:,None]*adv
    targets=torch.stack([base,base.flip(1),weights[:,None]*(adv-.5*adv.flip(1))])
    params=[p for p in net.parameters() if p.requires_grad]
    def grad(loss):
        out=torch.autograd.grad(loss,params,retain_graph=True)
        return torch.cat([v.flatten() for v in out])
    # The raw density is evaluated at the saved action and distribution parameters.
    ll=-torch.distributions.Normal(old+(mu[ix]-mu[ix].detach()),sd,validate_args=False).log_prob(acts).sum(-1)
    tied=mu[s][:,None]
    collapsed=-torch.distributions.Normal(old+(tied-tied.detach()),sd,validate_args=False).log_prob(acts).sum(-1)
    separate,errors=[],[]
    for col in selected.T:
        a,b=[torch.stack([grad((r*y*col[:,None]).sum()) for y in targets]) for r in (ll,collapsed)]
        den=a.norm(dim=1).clamp_min(1.e-9)
        errors.append(torch.cat(((a-b).norm(dim=1)/den,
            torch.stack([(a[2]-a[0]+.5*a[1]).norm()/den[2]]))))
        separate.append(a)
    out=torch.stack(separate)
    assert out.shape==(4,3,sum(p.numel() for p in params)) and out.isfinite().all()
    return out.detach().cpu(),torch.stack(errors).cpu(),float(delta.max().detach())


def piece(root,proof,centers,actor,card,output):
    assert sha(actor)==POLICY and card in (0,6) and os.environ['CUDA_VISIBLE_DEVICES']==f'{card},{card+1}'
    assert torch.cuda.device_count()==2
    torch.manual_seed(76311)
    torch.backends.cuda.matmul.allow_tf32=True
    # Use the original two cards for the two ranks. Only the sum is needed.
    start=4000 if not card else 4032
    f=torch.load(actor,weights_only=True,map_location='cpu')['actor_state_dict']
    cube=torch.empty((32,4,3,1749136))
    gaps,errors,ids=[],[],[]
    models={}
    for i,j,x,info in iterate(root,proof,centers):
        if not start<=i<start+32:
            continue
        ids.append((i,j))
        torch.cuda.set_device(j)
        device=f'cuda:{j}'
        if j not in models:
            net=network(TensorDict(info['observed'],batch_size=[len(x)]))
            net.load_state_dict(f,strict=True)
            models[j]=net.to(device).eval()
        result,err,delta=full(models[j],x,info,device)
        gaps.append(delta)
        errors.append(err)
        if not j:
            cube[i-start].copy_(result)
        else:
            cube[i-start]+=result
    assert ids==[(i,j) for i in range(start,start+32) for j in range(2)]
    value=dict(index=ids,card=card,policy=POLICY,archive=BASE,tensor=cube,errors=torch.stack(errors),gaps=gaps)
    with output.open('xb') as file:
        torch.save(value,file)


def direct_check(cube):
    assert cube.ndim==4 and cube.shape[:3]==(64,4,3) and cube.isfinite().all()
    out={}
    for i,k in enumerate(HEAD):
        sample=cube[:,i].view(16,4,3,-1)
        raw=[]
        for a in range(4):
            v=np.zeros(3)
            for chunk in sample[:,a].split(65536,dim=-1):
                g,h,b=chunk.double().unbind(1)
                y=torch.stack((g,g-.5*h,b),0)
                v+=y.var(1,unbiased=True).sum(1).numpy()
            raw.append(v)
        g,linear,direct=np.mean(raw,axis=0)
        out[k]=dict(linear=float(linear/g-1.),direct=float(direct/g-1.),gap=float((direct-linear)/g))
    return out


def merge(first,second,residual):
    assert sha(residual)==RESIDUAL
    fix=json.loads(residual.read_bytes())
    data=[]
    for path,card,start in [(first,0,4000),(second,6,4032)]:
        d=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        assert (d['archive'],d['card'],d['policy'])==(BASE,card,POLICY)
        assert d['index']==[(i,j) for i in range(start,start+32) for j in range(2)]
        assert d['tensor'].shape==(32,4,3,1749136) and d['errors'].shape==(64,4,4)
        assert d['errors'].isfinite().all() and len(d['gaps'])==64 and max(d['gaps'])<=1.e-5
        data.append(d)
    errors=torch.cat([d['errors'] for d in data],0)
    cube=torch.cat([d['tensor'] for d in data],0)
    direct=direct_check(cube)
    out=measure(grams(cube[:,:,:2]))
    for i,k in enumerate(HEAD):
        row=out['arms'][k]
        rho=fix['arms'][k]['all']['weighted']
        row['raw_ratio']=rho
        row['squared_advantage_change']=[.25-rho,1.-2*rho]
        np.testing.assert_allclose(direct[k]['linear'],row['half']['change'],atol=1.e-10)
        row['check']=direct[k]
        row['max_relative']=errors[:,i].amax(0).tolist()
    return dict(archive=BASE,residual=RESIDUAL,model=POLICY,device='cuda',workers=128,dimensions=cube.size(-1),
                max_abs=max(max(d['gaps']) for d in data),parts=[sha(first),sha(second)],width=4096,
                cards=[0,1,6,7],max_relative=errors.amax((0,1)).tolist(),**out)


if __name__=='__main__':
    torch.set_num_threads(4)
    if sys.argv[1]=='merge':
        print(json.dumps(merge(*map(Path,sys.argv[2:])),allow_nan=False,indent=2))
    else:
        piece(*map(Path,sys.argv[1:5]),int(sys.argv[5]),Path(sys.argv[6]))

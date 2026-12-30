"""Read-only mean-parameter policy responses on 847 matched pairs of old training observations."""
from hashlib import sha256
import json,sys
from pathlib import Path
import torch
from tensordict import TensorDict
from dense_gram import digest,locate_std,DIM,START,NETS
from fork_panel import validate
from guard import limits

PANEL='6b3987c144d5f52cfc26a7a25e72d553a7408d441b7c8fe8c8b35ce77aa6a931'
STD='distribution.std_param'
N=847


def network(obs):
    """Instantiate the pinned feedforward actor on CPU, including its input normalizer."""
    from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
    enc=dict(perception=dict(class_name='isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder',
                             output_dim=128,hidden_dims=[256],activation='elu',last_activation='elu'))
    noise=dict(class_name='GaussianDistribution',std_type='scalar',init_std=1.)
    return SimBaModel(obs[:2],dict(actor=['policy','perception']),'actor',8,activation='swish',
                      obs_normalization=True,encoder_cfg=enc,distribution_cfg=noise).eval()


def input_pairs(path):
    assert digest(path)==PANEL
    f=torch.load(path,map_location='cpu',weights_only=False)
    r,s=f['rows'],f['states']
    validate(r,s)
    take=(s['lead']==5)&r['flags'][s['id'],1:4].any(-1)
    ids=s['id']
    def indices(control):
        j=(take&(s['control']==control)).nonzero().flatten()
        return j[ids[j].argsort()]
    src,other=indices(False),indices(True)
    assert len(src)==901 and len(other)==N
    src=src[torch.isin(ids[src],ids[other])]
    assert len(src)==N and (ids[src]==ids[other]).all() and len(ids[src].unique())==N
    assert torch.equal(s['cell'][src]%5,s['cell'][other]%5)
    assert torch.equal(s['age'][src],s['age'][other])
    assert (s['lane'][src]!=s['lane'][other]).all()
    j=torch.cat((src,other))
    obs=TensorDict({k:s['obs_'+k][j] for k in ('policy','perception')},batch_size=[2*N])
    assert obs['policy'].shape==(2*N,150) and obs['perception'].shape==(2*N,2304)
    return obs,dict(count=N,tasks=torch.bincount(s['cell'][src]%5,minlength=5).tolist(),
                    ids=sha256(j.numpy().tobytes()).hexdigest())


def clipped(mu,s,b):
    assert mu.ndim==2 and mu.shape[1]==8 and s.shape==(8,) and b.shape==(7,)
    assert mu.dtype==s.dtype==b.dtype==torch.double and min(b)>0 and min(s)>0
    m,t=mu[:,:7],s[:7]
    l=(-b-m)/t
    u=(b-m)/t
    cdf=torch.special.ndtr
    phi=lambda z:torch.exp(-.5*z*z)/(2*torch.pi)**.5
    mid=m*(cdf(u)-cdf(l))+t*(phi(l)-phi(u))
    z=mid+b*(cdf(-u)-cdf(l))
    assert (z.abs()<=b+1.e-9).all()
    return torch.cat([z,mu[:,7:]],1)


def moved(base,delta):
    assert delta.dtype==torch.double and delta.shape==(DIM,) and torch.isfinite(delta).all()
    at=0
    out=dict(base)
    for k,x in base.items():
        if k.startswith('obs_normalizer.'):
            continue
        assert x.dtype==torch.float32
        y=delta[at:at+x.numel()].reshape_as(x)
        out[k]=(x.double()+y).float()
        at+=x.numel()
    assert at==len(delta)
    return out


def inner(raw):
    # Per row, only KxK summaries are needed for synchronous deletion.
    assert raw.ndim==3 and raw.dtype==torch.double and torch.isfinite(raw).all()
    own=raw@raw.transpose(1,2)
    other=raw@(raw.sum(0)-raw).transpose(1,2)
    return dict(own=own.tolist(),other=other.tolist())


@torch.inference_mode()
def run(gram,folder,model,panel):
    a=json.loads(gram.read_bytes())
    methods=a['methods']
    law=methods==list('PXS')
    assert law or methods==list('PRWC')
    assert a['actor']==START and a['network']==NETS and a['labels']==['sweep','first','update']
    assert a['tag']==folder.name and a['part'] in ('pilot','formal')
    count=96 if a['part']=='formal' else 2
    first=(1151000 if law else 1161000)-(2 if count==2 else 0)
    rows=a['rows']
    assert [r['index'] for r in rows]==list(range(first,first+count))
    assert len(set(r['vector'] for r in rows))==count
    locate_std(model)
    base=torch.load(model,map_location='cpu',weights_only=False)['actor_state_dict']
    flat=torch.cat([x.flatten() for k,x in base.items() if not k.startswith('obs_normalizer.')])
    pin=sha256(flat.numpy().tobytes()).hexdigest()
    obs,match=input_pairs(panel)
    torch.manual_seed(1152847)
    net=network(obs)
    assert [k for k,x in net.named_parameters()]==[k for k in base if not k.startswith('obs_normalizer.')]
    b=limits('cpu',.9).double()
    def read(weights):
        net.load_state_dict(weights,strict=True)
        assert not net.training
        mu=net(obs).double()
        assert mu.shape==(2*N,8) and torch.isfinite(mu).all()
        return clipped(mu,weights[STD].double(),b)
    init=read(base)
    assert torch.equal(init,read(moved(base,torch.zeros(DIM,dtype=torch.double))))
    scale=base[STD].double()
    data=[]
    for row in rows:
        path=folder/('vector-'+str(row['index'])+'.pt')
        assert digest(path)==row['vector']
        vec=torch.load(path,map_location='cpu',weights_only=True)
        assert vec.shape==(3,len(methods),DIM) and vec.dtype==torch.double
        block=[]
        for i,m in enumerate(methods):
            delta=vec[2,i]
            for c in row['cards']:
                r=c[m]
                assert r['parameter']==pin
                assert abs(float(delta@delta)+r['order_noise']/2-r['update_square'])<1.e-9*r['update_square']
            y=read(moved(base,delta))
            block.append((y-init)/scale)
        data.append(torch.stack(block))
    assert torch.equal(init,read(base))
    v=torch.stack(data)/(N*8)**.5
    assert v.shape==(count,len(methods),2*N,8) and torch.isfinite(v).all()
    groups={label:inner(q.flatten(2)) for label,q in zip(('safety','control'),v.split(N,dim=2),strict=True)}
    return dict(source=digest(gram),network=NETS,actor=START,part=a['part'],panel=PANEL,
                match=match,arms=methods,limits=b.tolist(),sigma=scale.tolist(),data=groups,
                elapsed_step_ids=[r['index'] for r in rows])


if __name__=='__main__':
    gram,folder,model,panel,out=map(Path,sys.argv[1:])
    result=run(gram,folder,model,panel)
    with out.open('x') as p:
        json.dump(result,p,sort_keys=True,allow_nan=False,separators=(',',':'))
    print(result['part'],result['match'],result['arms'],digest(out))

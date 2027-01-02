"""Draw a fixed microbatch from the last one, two or four independent candidate windows."""
import torch
from norm_draw import scores,sample,FLOOR,INTERVAL
from target_training import fingerprint

N=4096*32
SIZE=N//4
BETA={'z':0.}
SCALE={'pz':1,'nz':1,'dz':2,'fz':4}
ARMS=tuple(SCALE)
HOLD=[]

def view(st,save):
    f=dict(observations=st.observations, actions=st.actions, values=st.values,
           advantages=st.advantages, returns=st.returns,old_actions_log_prob=st.actions_log_prob)
    f.update({i:x for i,x in enumerate(st.distribution_params)})
    assert 0 in f and 1 in f and 2 not in f
    values={k:v.flatten(0,1) for k,v in f.items()}
    if not save:
        return values
    # Snapshot tensor leaves explicitly at the A/B boundary, including nested observations.
    from tensordict import TensorDict
    obs=values['observations']
    assert tuple(obs.batch_size)==(N,)
    def copy_tensor(x):
        return x.detach().contiguous().clone()
    out={k:(TensorDict({q:copy_tensor(obs[q]) for q in obs.keys()},batch_size=[N],device=obs.device)
            if k=='observations' else copy_tensor(x)) for k,x in values.items()}
    return out


def key(d):
    from target_training import fingerprint
    obs=d['observations']
    return fingerprint([*(obs[k] for k in sorted(obs.keys())),*(v for k,v in d.items() if k!='observations')])


def concatenate(views,m):
    assert len(views)==4 and m in (1,2,4)
    items=views[-m:]
    assert all(list(v)==list(items[0]) for v in items)
    flat={k:items[0][k] if m==1 else torch.cat([v[k] for v in items],0) for k in items[0]}
    assert all(len(v)==N*m for v in flat.values())
    return flat


def proposal(g):
    # Fixed block order: avoid a device-wide scan whose rounding can depend on scheduling.
    assert g.ndim==1 and g.dtype==torch.double
    n=g.numel()
    total=g.sum()
    p=(1.-FLOOR)*g/torch.where(total>0,total,1.)+FLOOR/n
    m=min(n,1024)
    assert n%m==0 and n<=524288
    rows=p.reshape(-1,m).cumsum(1)
    prefix=rows[:,-1].contiguous().cumsum(0)
    shift=torch.cat([prefix.new_zeros(1),prefix[:-1]])
    cdf=(rows+shift[:,None]).reshape(-1)
    cdf=cdf/cdf[-1]
    prob=cdf.diff(prepend=cdf.new_zeros(1))
    torch._assert_async((torch.isfinite(prob)&(prob>=.999*FLOOR/n)).all(),'invalid L2 table')
    return cdf,prob


def choices(kind,n,gen,weights,updates,size=SIZE):
    assert n==len(weights) and kind in SCALE and n==4*size*SCALE[kind]
    d=weights.device
    if kind=='pz':
        ids=torch.randperm(n,device=d,generator=gen).reshape(4,-1)
    for j in range(20):
        if kind=='pz':
            ix=ids[j%4]
            yield ix,weights[ix].float(),weights.new_tensor(0.)
            continue
        g=updates(j)
        cdf,q=proposal(g)
        assert len(q)==n
        iw=(weights/(n*q)).float().double()
        err=(n*q*iw/weights-1.).abs().max()
        torch._assert_async(err<1.e-6,'invalid enlarged pool weights')
        ix,bw=sample(cdf,q,weights,n,size,gen)
        torch._assert_async((bw==iw[ix].float()).all(),'wrong row weights')
        yield ix,bw,err


class Draw:
    def __init__(self,alg,mass,arm,seed):
        assert arm in ARMS and mass.numel()==N and (mass==1).all()
        assert alg.entropy_coef==0 and FLOOR==.1 and INTERVAL==1
        self.alg=alg
        self.gen=torch.Generator(device=mass.device).manual_seed(seed)
        self.kind=arm
        self.m=SCALE[arm]
        self.w=mass.flatten().double().repeat(self.m)
        self.rows=[]
        self.errors=[]
        self.positions=[]
        self.weight=[]

    @torch.no_grad()
    def batches(self,num_mini_batches,num_epochs):
        assert (num_mini_batches,num_epochs)==(4,5)
        s=self.alg.storage
        source=concatenate(HOLD,self.m)
        params=source.pop(0),source.pop(1)
        def update(j):
            assert j==len(self.rows)
            self.positions.append(j)
            return scores(self.alg,source,self.w)
        for ids,bw,err in choices(self.kind,self.m*N,self.gen,self.w,update):
            b=s.Batch(**{k:v[ids] for k,v in source.items()},
                      old_distribution_params=tuple(x[ids] for x in params))
            b.loss_weight=bw
            self.rows.append(ids)
            self.weight.append(bw)
            self.errors.append(err)
            yield b

    def read(self):
        assert self.positions==list(range(0 if self.kind=='pz' else 20))
        assert len(self.rows)==len(self.weight)==20
        x=torch.stack(self.rows)
        w=torch.stack(self.weight)
        assert x.shape==w.shape==(20,SIZE) and x.min()>=0 and x.max()<self.m*N
        if self.kind=='pz':
            assert torch.equal(x[:4].repeat(5,1),x)
            assert (torch.bincount(x[:4].flatten(),minlength=N)==1).all() and (w==1).all()
        used=torch.bincount(x.flatten()//N,minlength=self.m)
        assert len(used)==self.m and used.min()>0 and used.sum()==SIZE*20
        return dict(index_sha=fingerprint([x]),weight_sha=fingerprint([w]),selection=fingerprint([x,w]),first=fingerprint([x[0],w[0]]),usage=used.tolist(),
                    error=float(torch.stack(self.errors).max()),refresh=len(self.positions))

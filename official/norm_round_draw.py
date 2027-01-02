"""Matched iid draws with probabilities recomputed immediately before every optimizer step."""
import torch
from norm_draw import proposal,scores,sample,FLOOR,INTERVAL
from target_training import fingerprint

N=4096*32
SIZE=N//4
BETA=dict(z=0.,d=.0024,o=.006)
ARMS=tuple(a+b for b in BETA for a in ('p','u','n'))


def choices(kind,n,gen,weights,updates):
    assert n==len(weights) and n%4==0 and kind in 'pun' and len(kind)==1
    d=weights.device
    if kind=='p':
        ids=torch.randperm(n,device=d,generator=gen).reshape(4,-1)
    if kind=='u':
        unif=torch.ones(n,device=d,dtype=torch.double)/n
        grid=unif.cumsum(0)
    for j in range(20):
        if kind=='p':
            index=ids[j%4]
            yield index,weights[index].float(),weights.new_tensor(0.)
            continue
        if kind=='u':cdf,q=grid,unif
        else:
            g=updates(j)
            cdf,q=proposal(g)
        iw=(weights/(n*q)).float().double()
        err=(n*q*iw/weights-1.).abs().max()
        torch._assert_async(err<1.e-6,'weight')
        ix,bw=sample(cdf,q,weights,n,n//4,gen)
        torch._assert_async((bw==iw[ix].float()).all(),'wrong row weights')
        yield ix,bw,err


class Draw:
    def __init__(self,alg,mass,arm,seed):
        assert arm in ARMS and mass.numel()==N and (mass==1).all()
        assert alg.entropy_coef==BETA[arm[1]] and FLOOR==.1 and INTERVAL==1
        self.alg=alg
        self.gen=torch.Generator(device=mass.device).manual_seed(seed)
        self.kind=arm[0]
        self.w=mass.flatten().double()
        self.rows=[]
        self.errors=[]
        self.positions=[]
        self.weight=[]

    @torch.no_grad()
    def batches(self,num_mini_batches,num_epochs):
        assert (num_mini_batches,num_epochs)==(4,5)
        s=self.alg.storage
        dist=s.distribution_params
        assert len(dist)==2
        fields=dict(observations=s.observations,actions=s.actions,values=s.values,
                    advantages=s.advantages,returns=s.returns,old_actions_log_prob=s.actions_log_prob)
        flat={k:v.flatten(0,1) for k,v in fields.items()}
        params=[q.flatten(0,1) for q in dist]
        def update(j):
            assert j==len(self.rows)
            self.positions.append(j)
            return scores(self.alg,flat,self.w)
        for ids,bw,err in choices(self.kind,N,self.gen,self.w,update):
            b=s.Batch(**{k:v[ids] for k,v in flat.items()},
                      old_distribution_params=tuple(x[ids] for x in params))
            b.loss_weight=bw
            self.rows.append(ids)
            self.weight.append(bw)
            self.errors.append(err)
            yield b

    def read(self):
        assert self.positions==list(range(20 if self.kind=='n' else 0))
        assert len(self.rows)==len(self.weight)==20
        x=torch.stack(self.rows)
        w=torch.stack(self.weight)
        assert x.shape==w.shape==(20,SIZE)
        if self.kind=='p':
            assert torch.equal(x[:4].repeat(5,1),x)
            assert (torch.bincount(x[:4].flatten(),minlength=N)==1).all()
        if self.kind!='n':assert (w==1).all()
        return dict(selection=fingerprint([x,w]),first=fingerprint([x[0],w[0]]),
                    error=float(torch.stack(self.errors).max()),refresh=len(self.positions))

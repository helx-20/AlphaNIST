"""Retain four paired batches at a fixed actor. No changes to the algorithm's updates or live storage."""
import torch
from ranked_draw import ARMS,book

N=4096*32
HOLD={}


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


def batches(st,ids,w):
    views=HOLD['sets']
    m=len(w)//N
    assert ids.shape==(20,N//4) and len(w)==N*m and m in (1,2,4) and len(views)==4
    def run(num_mini_batches,num_epochs):
        assert num_mini_batches==4 and num_epochs==5
        for row in ids.unbind(0):
            cells=row.reshape(m,-1)-N*torch.arange(m,device=w.device)[:,None]
            def take(k):
                if m==1:return views[0][k][cells[0]]
                return torch.cat([views[j][k][cells[j]] for j in range(m)],dim=0)
            batch=st.Batch(**{k:take(k) for k in views[0] if isinstance(k,str)},
                old_distribution_params=(take(0),take(1)))
            batch.loss_weight=w[row]
            yield batch
    return run


def draw(alg,mass,seed):
    assert len(HOLD['cost'])==4 and bool((mass==1).all())
    return book(HOLD['cost'],seed)


@torch.no_grad()
def pair(alg,mass,serial,rank,pilot):
    import clean_shadow as s
    from target_training import fingerprint
    from clean_four import measure
    from strata_order import signals
    assert mass.shape==(32,4096) and bool((mass==1).all())
    st=alg.storage
    assert st.step==32 and s.steps(alg)==2260020
    groups=torch.arange(N,device=mass.device).view(-1,4)
    v=measure(alg.actor,st,groups,mass.flatten().double(),alg.entropy_coef)
    cost=v.diagonal(dim1=1,dim2=2).reshape(-1).clamp_min(0.)
    assert cost.shape==(N,) and cost.isfinite().all() and cost.sum()>0
    sigma,mu=signals(st,alg.actor.distribution,alg.entropy_coef)
    assert serial%2==0
    j=serial//2%4
    if j==0:
        assert not HOLD
        HOLD.update(sets=[],cost=[],tags=[],index=serial)
    assert len(HOLD['sets'])==j and HOLD['index']+2*j==serial
    pieces=view(st,j<3)
    tag=key(pieces)
    assert tag==key(view(st,False)) and tag not in HOLD['tags']
    HOLD['sets'].append(pieces)
    HOLD['tags'].append(tag)
    HOLD['cost'].append((cost,sigma,mu))
    info=dict(batch=tag,energy=fingerprint([cost]),four=float(sigma.double().mean()),
              output=float(mu.double().mean()))
    if j!=3:
        return None,dict(serial=serial,data=s.storage_key(st),**info)
    assert [key(z) for z in HOLD['sets']]==HOLD['tags']
    x,r=s.replay(alg,mass,serial,rank,pilot)
    assert [key(z) for z in HOLD['sets']]==HOLD['tags']
    r.update(**info,retained=HOLD['tags'])
    HOLD.clear()
    return x,r


def activate():
    import clean_shadow as s
    import clean_sample as c
    assert not HOLD and s.ARMS[0]=='same' and c.replay is s.replay
    s.ARMS,s.from_rollout,s.generator=ARMS,draw,batches
    c.replay=pair
    print('RANKED_METHODS',ARMS,flush=True)

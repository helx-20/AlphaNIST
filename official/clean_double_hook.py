"""Hold A while B is collected. No changes to the algorithm's updates or live storage."""
import torch
from clean_double_select import ARMS,book

N=4096*32
HOLD={}


def view(st,save):
    f=dict(observations=st.observations, actions=st.actions, values=st.values,
           advantages=st.advantages, returns=st.returns,old_actions_log_prob=st.actions_log_prob)
    f.update({i:x for i,x in enumerate(st.distribution_params)})
    assert 0 in f and 1 in f and 2 not in f
    return {k:v.flatten(0,1).clone() if save else v.flatten(0,1) for k,v in f.items()}


def key(d):
    from target_training import fingerprint
    obs=d['observations']
    return fingerprint([*(obs[k] for k in sorted(obs.keys())),*(v for k,v in d.items() if k!='observations')])


def batches(st,ids,w):
    a,b=HOLD['a'],HOLD['b']
    assert ids.shape==(20,N//4) and len(w) in (N,2*N)
    def run(num_mini_batches,num_epochs):
        assert num_mini_batches==4 and num_epochs==5
        for row in ids.unbind(0):
            def take(k):
                if len(w)==N:return a[k][row]
                return torch.cat((a[k][row[:N//8]],b[k][row[N//8:]-N]),dim=0)
            batch=st.Batch(**{k:take(k) for k in a if isinstance(k,str)},
                           old_distribution_params=(take(0),take(1)))
            batch.loss_weight=w[row]
            yield batch
    return run


def draw(alg,mass,seed):
    assert HOLD['index']>0 and bool((mass==1).all())
    return book(HOLD['left'],HOLD['right'],seed)


@torch.no_grad()
def pair(alg,mass,serial,rank,pilot):
    import clean_shadow as s
    from target_training import fingerprint
    from clean_four import measure
    assert mass.shape==(32,4096) and bool((mass==1).all())
    st=alg.storage
    assert st.step==32 and s.steps(alg)==1680020
    groups=torch.arange(N,device=mass.device).view(-1,4)
    v=measure(alg.actor,st,groups,mass.flatten().double(),alg.entropy_coef)
    cost=v.diagonal(dim1=1,dim2=2).reshape(-1).clamp_min(0.)
    assert cost.shape==(N,) and cost.isfinite().all() and cost.sum()>0
    if serial%4==0:
        assert not HOLD
        a=view(st,True)
        HOLD.update(a=a,left=cost,index=serial,tag=key(a))
        assert key(view(st,False))==HOLD['tag']
        return None,dict(serial=serial,data=s.storage_key(st),left=HOLD['tag'],energy=fingerprint([cost]))
    assert serial%4==2 and HOLD['index']+2==serial
    assert key(HOLD['a'])==HOLD['tag'] and not torch.equal(cost,HOLD['left'])
    HOLD.update(b=view(st,False),right=cost)
    assert key(HOLD['b'])!=HOLD['tag']
    x,r=s.replay(alg,mass,serial,rank,pilot)
    assert key(HOLD['a'])==HOLD['tag']
    r.update(left=HOLD['tag'],energy=fingerprint([cost]))
    HOLD.clear()
    return x,r


def activate():
    import clean_shadow as s
    import clean_sample as c
    assert not HOLD and s.ARMS[0]=='same' and c.replay is s.replay
    s.ARMS,s.from_rollout,s.generator=ARMS,draw,batches
    c.replay=pair
    print('DOUBLE_METHODS',ARMS,flush=True)

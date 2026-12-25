"""Compare all decisions, including pre-warm blocks, to a direct scalar selection."""
import numpy as np
import torch
from types import SimpleNamespace
from cadence_order import CLOCK,CHECK,CadenceOrder,budgets,FULL,FIRST,REF,ROOM
from stream_order import Event
from stream_credit import replicate,verify,prefix,paths


def tests():
    assert len(CHECK)==207 and CHECK[0]==2 and len(CLOCK)==32
    assert np.array_equal(np.sum([budgets(t,40) for t in CLOCK],0),[128]*4)
    assert budgets(352,15)==[7,0,7,4] and budgets(356,1)==[0,0,0,0]
    assert budgets(358,5)==[0,0,0,2]
    for seed in range(3):
        rng=np.random.default_rng(seed)
        order=torch.from_numpy(rng.permutation(FULL))
        rule=CadenceOrder(order,16100+seed,seed%2,32)
        pool=np.sort(order.numpy()[REF+ROOM:])
        last=[set() for _ in range(4)]
        b=np.zeros(FULL,dtype=int)
        offset=0
        for t in CHECK:
            # Irregular births, explicit ties and age boundaries, some empty check times.
            if seed!=2:
                born=rng.choice(pool,size=(40 if seed==0 else t%38),replace=False)
                b[born]=t
                b[(t-b)>128]=t-1
            else:
                b[t-b>349]=t
            a=t-b
            net=rng.integers(-2,4,FULL) if t%18 else -np.ones(FULL)
            z=torch.from_numpy(np.c_[-net,net].astype(float))
            got=rule.choose(t,torch.from_numpy(a),z)
            expected=np.zeros((FULL,4),dtype=bool)
            fresh=int((a[pool]==0).sum())
            eligible=pool[(a[pool]>=32)&(a[pool]<=128)&(net[pool]>0)]
            ranked=eligible[np.lexsort((eligible,-net[eligible]))]
            limits=(16 if t%8==0 else 0,16 if t%8==4 else 0,8 if t%4==0 else 0,4)
            for j,n in enumerate(limits):
                carry=min(n,fresh//2)
                for lane in ranked:
                    if carry==0:
                        break
                    key=lane,b[lane]
                    if key not in last[j]:
                        expected[lane,j]=True
                        last[j].add(key)
                        carry-=1
            src=np.flatnonzero(expected.any(1))
            np.testing.assert_array_equal(got.source,src)
            np.testing.assert_array_equal(got.membership,expected[src])
            n=len(src) if t>=FIRST else 0
            assert torch.equal(got.destination,order[REF+offset:REF+offset+n])
            offset+=n
        assert rule.finish()==offset and (offset>0)==(seed<2)

    x=torch.arange(32*FULL).reshape(32,FULL).float()
    for k in range(0,32,2):
        s,d,a=torch.tensor([7]),torch.tensor([5]),torch.tensor([32])
        st=SimpleNamespace(step=32,observations={'x':x.clone()},actions=x.clone(),rewards=x.clone(),
             values=x.clone(),actions_log_prob=x.clone(),distribution_params=[x.clone(),x.clone()],
             dones=torch.zeros_like(x,dtype=torch.bool))
        if k:
            st.dones[k-1,5]=True
        st.dones[k,5]=True
        pick=Event(FIRST+k,s,d,None,a,0,0,[])
        replicate(st,FIRST,pick)
        assert torch.equal(st.actions[:k,5],x[:k,7]) and torch.equal(st.actions[k:,5],x[k:,5])
        for v in st.distribution_params:
            v[k,5]=v[k,7]
        adv=torch.zeros_like(x)
        adv[:k+1,7]=(.995*.9)**torch.arange(k,-1,-1)
        assert verify(adv,st,FIRST,pick)<1.e-6
        assert prefix(FIRST,k,s,d,a)[0].tolist()==list(range(k))
        mask,steps,active=paths(FIRST,torch.tensor([FIRST+k]*2),a.repeat(2),torch.tensor([7,5]),
                                torch.ones(2,dtype=torch.bool),st.dones)
        assert mask.sum(1).tolist()==[32,k+1] and steps.tolist()==[32-k,1] and active.tolist()==[True,False]
    print('CADENCE_ORDER_OK',len(CHECK)*3,'checks, all 16 local offsets')


if __name__=='__main__':
    torch.set_num_threads(2)
    tests()

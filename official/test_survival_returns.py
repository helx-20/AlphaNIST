"""Independent finite-lottery check and rollout regression for prefix compensation."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch

from fork_returns import ForkReturns
from test_fork_returns import learner
from survival_returns import SurvivorReturns, check


def attach(s,t,low,drop,src=0):
    ids=torch.as_tensor(low,dtype=torch.long)
    dest=ids[drop:drop+1]
    keep=ids[torch.arange(4)!=drop]
    s.alg.storage.step=t%32
    plan=SimpleNamespace(src=torch.tensor([src]),fan=torch.tensor([2]),owner=torch.tensor([0]),
                         dst=dest,keep=keep[None,:])
    s.record(t,plan)
    if t%32:
        s.alg.storage.dones[t%32-1,dest]=True
    s.alg.storage.step=32
    return keep


def ledger(*ticks):
    rows=np.zeros((len(ticks),8),dtype=np.float32)
    rows[:,0]=ticks
    rows[:,7]=1
    return rows


def enumeration():
    tail=torch.tensor([-.5,1.25,1.,0.])
    low=[1,2,3,4]
    traces=[]
    costs=[]
    for tape in [ForkReturns,SurvivorReturns]:
        rows=[]
        for drop in range(4):
            alg=learner()
            st=alg.storage
            f=tape(alg)
            keep=attach(f,8,low,drop)
            st.values.fill_(.25)
            st.rewards[7,low[drop],0]=.25   # displaced bootstrap
            st.rewards[8,low,0]=tail+.25
            st.rewards[8,low[drop],0]=3.25
            st.rewards[8,0,0]=1.25
            st.dones[8]=True
            st.dones[4]=True
            f.compute(torch.zeros(12,1))
            assert st.returns[7,0,0]==2.25 and st.returns[8,0,0]==1.25
            assert st.returns[7,low[drop],0]==.25
            assert torch.equal(st.returns[8,keep,0],st.rewards[8,keep,0])
            assert not st.returns[:5].any()
            rows.append(st.returns[7,low,0]-.25)
            if isinstance(f,SurvivorReturns):
                kept=f.data()['rows'][0]
                assert kept[:,2].tolist()==[3]*3
                torch.testing.assert_close(kept[:,3],tail[torch.arange(4)!=drop])
                costs.append(kept[:,3].var()*4/3)
        traces.append(torch.stack(rows))
    for v,expected,mse in zip(traces,[tail*.75,tail],[tail**2/4,tail**2/3],strict=True):
        torch.testing.assert_close(v.mean(0),expected)
        torch.testing.assert_close(((v-tail)**2).mean(0),mse)
    torch.testing.assert_close(((traces[1]-tail).sum(1)**2).mean(),torch.stack(costs).mean())
    torch.testing.assert_close(((traces[0]-tail).sum(1)**2).mean(),tail.square().mean())


def rollout():
    torch.manual_seed(34)
    alg=learner(16)
    alg.gamma,alg.lam=.995,.9
    f=SurvivorReturns(alg)
    st=alg.storage
    st.rewards.normal_()
    st.values.uniform_(-1.,1.)
    for tick,start in [(8,0),(16,6),(24,10)]:
        attach(f,tick,[1,2,3,4],0,start)
        st.values[tick,1]=st.values[tick,start]
    # A previously retained lane can enter a new draw after reset, even if
    # the action at the previous fork was terminal.
    st.dones[8,1:5]=True
    st.dones[20,1:5]=True
    st.dones[21,4]=True
    old=deepcopy(alg)
    baseline=ForkReturns(old)
    baseline.edges=deepcopy(f.edges)
    last=torch.randn(16,1)
    baseline.compute(last)
    f.compute(last)
    assert f.summary(1)[:2]==[3,3]
    before=old.storage.returns-old.storage.values
    expected=old.storage.returns.clone()
    for tick,first in [(8,0),(16,9),(24,21)]:
        for i in (2,3,4):
            for k in range(tick-1,first-1,-1):
                if st.dones[k,i]: break
                expected[k,i,0]+=before[tick,i,0]/3*(.995*.9)**(tick-k)
    torch.testing.assert_close(st.returns,expected,atol=1.e-6,rtol=1.e-6)
    torch.testing.assert_close(st.returns[[8,16,24]],old.storage.returns[[8,16,24]])
    raw=st.returns-st.values
    torch.testing.assert_close(st.advantages,(raw-raw.mean())/(raw.std()+1.e-8),rtol=0,atol=0)
    # A draw at local zero applies to a fresh rollout. There is no preceding target.
    attach(f,32,[1,2,3,4],0)
    prior_delta=raw.double()-before.double()
    st.dones.zero_()
    st.rewards.normal_()
    st.values.zero_()
    f.compute(last)
    assert f.summary(2)[:2]==[3,3] and not f.survivors
    events=ledger(8,16,24,32)
    data=f.data()
    result=check(data,events,16,2)
    assert result['prefixes']==(8+7+3)*3-1
    assert result['draws']==3 and result['survivors']==9
    assert abs(result['raw_rms']-np.sqrt(float(prior_delta.square().sum())/1024))<1.e-10
    for j in range(15):
        bad=deepcopy(data)
        if j==0: bad['rows'][0,0,0]=32
        if j==1: bad['rows'][0,0,3]=22
        if j==2: bad['rows'][0,0,2]=9
        if j==3: bad['rows'][0,0,1]=bad['rows'][0,1,1]
        if j==4: bad['updates'][0,2]=0.
        if j==5: bad['updates'][1,9]+=.5
        if j==6: bad['updates'][0,4]=1000
        if j==7: bad['rows']=bad['rows'][1:]
        if j==8: bad['lam']=.95
        if j==9: bad['rows'][1,0,2]=8
        if j==10: bad['updates'][0,5]*=2
        if 11<=j<=13: bad['updates'][:,(4,6,10)[j-11]]=0
        if j==14: bad['updates'][0,10]*=.5
        try:
            check(bad,events,16,2)
        except AssertionError:
            pass
        else:
            raise AssertionError(f'accepted mutation {j}')


@torch.inference_mode()
def realistic(quota):
    from light_split import plan,transfer
    n=4096
    updates=36
    alg=learner(n)
    alg.gamma,alg.lam=.995,.9
    g=torch.Generator().manual_seed(570)
    random=lambda:torch.rand(n,generator=g)
    st=alg.storage
    tape=SurvivorReturns(alg)
    tasks=torch.arange(n)%5
    weights=torch.ones(n)
    age=torch.zeros_like(tasks)
    last=torch.zeros_like(age)
    counter=eligible=0
    history=[]
    for t in range(32*updates):
        j=t%32
        st.step=j
        st.values[j,:,0]=random()
        if t and t%8==0:
            p=plan(tasks,age,weights,random(),g,quota=quota)
            assert len(p.src)>0
            tape.record(t,p)
            history.extend([[t]+[0]*6+[v] for v in (p.fan-1).tolist()])
            if j:
                st.dones[j-1,p.dst,0]=True
                st.rewards[j-1,p.dst,0]+=alg.gamma*st.values[j,p.dst,0]
                eligible+=int(age[p.keep].clamp_max(j).sum())
                counter+=len(p.dst)
            st.values[j,p.dst]=st.values[j,p.src[p.owner]]
            age[p.dst]=age[p.src[p.owner]]
            transfer(weights,last,p)
        end=(random()<.017)|(age>=349)
        st.dones[j,:,0]=end
        st.rewards[j,:,0]=end.float()*(random()>.02).float()
        age+=1
        age[end]=0
        last[end]=t+1
        weights[end]=1
        if j==31:
            st.step=32
            tape.compute(random()[:,None])
    stats=check(tape.data(),np.array(history),n,updates)
    assert stats['prefixes']==eligible and stats['draws']==counter
    print('SURVIVOR_ROLLOUT',quota,counter,eligible,stats['standardized_rms'])


if __name__=='__main__':
    torch.set_num_threads(1)
    enumeration()
    rollout()
    realistic(50)
    realistic(100)
    print('SURVIVOR_RETURNS_OK')

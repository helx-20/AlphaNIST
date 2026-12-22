"""Roll two batches through the real coverage, returns and sparse accounting."""
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

from test_fork_returns import learner
from tree_slots import SlotAudit
from score_report import verify
from score_audit import ScoreAudit
from score_returns import ScoreReturns
from risk_coverage import Coverage
from risk_draw import indices
from state_risk import load


class Copy:
    def __init__(self,*arrays):
        self.arrays=arrays
    def copy(self,src,dst,obs):
        for x in self.arrays:
            x[dst]=x[src]


@torch.inference_mode()
def example(folder,n=256):
    ticks=96
    torch.manual_seed(506412)
    coin=torch.Generator().manual_seed(387225)
    alg=learner(n)
    st=alg.storage
    st.device='cpu'
    st.num_envs=n
    pool=ScoreReturns(alg)
    cells=torch.arange(350)%35
    audit=ScoreAudit(n,'cpu',folder/'test',ticks)
    audit.slots=SlotAudit(cells,list('abcdefg'))
    cov=Coverage(st,folder/'cov.pt',True)
    slots=torch.randint(len(cells),(n,))
    draws=slots.bincount(minlength=len(cells))
    first=slots.clone()
    task_cell=cells[slots]
    w=torch.ones(n)
    age=torch.zeros(n,dtype=torch.long)
    last=age.clone()
    acc=SimpleNamespace(sampled_slots=slots,sampled_cells=task_cell,episode_ratio=w)
    physical=Copy(slots,task_cell,age)
    history=torch.empty((32,n))
    fail=torch.empty_like(history,dtype=torch.bool)
    for t in range(ticks):
        j=t%32
        st.step=j
        if t:
            previous=st.rewards.clone()
            flags=st.dones.clone()
            cnt=audit.apply(t,acc,age,torch.rand(n)**4,coin,physical,None,cov,pool,last)
            assert torch.equal(st.rewards,previous) and torch.equal(st.dones,flags)
            if t==32 or t==64:
                assert cnt>0 and not pool.edges
        task=task_cell%5
        before=slots.clone()
        age_before=age.clone()
        done=torch.rand(n)<.36
        safety=done&(torch.rand(n)<.31)
        st.rewards[j,:,0]=torch.randn(n)
        st.dones[j,:,0]=done
        history[j]=w
        fail[j]=safety
        cov.record(t+1,before,done,safety)
        age+=1
        age[done]=0
        slots[done]=torch.randint(len(cells),(int(done.sum()),))
        task_cell[done]=cells[slots[done]]
        draws+=slots[done].bincount(minlength=len(cells))
        audit.record(t+1,cov.roots[j],before,task,age_before,w,done,safety,safety,safety,slots)
        last[done]=t+1
        w[done]=1
        if j==31:
            st.step=32
            pool.compute(torch.zeros(n,1))
            sampled=indices(history,coin)
            normalized=history.flatten().double()*(history.numel()/history.double().sum())
            cov.consume(fail,history,sampled,normalized)
    audit.save(ticks,0)
    cov.save(ticks)
    a=dict(ticks=ticks,draws=draws,first=first,slots=audit.slots.data())
    d=load(folder/'test-0.pt')
    c=load(folder/'cov.pt')
    meta,bucket,rows=verify(0,a,d,c,n)
    assert meta['prefix_copies']==pool.summary(3)[1] and meta['boundary_copies']>0
    assert meta['repeated']>0 and meta['max_path']<=32
    assert meta['starts']+meta['copies']+meta['final_unused']==draws.sum()
    assert bucket[:,:,0].sum()==n*ticks and bucket[:,:,2].sum()==len(rows)
    assert (d['ends'][:,3]>1).any() and (rows[:,4]>1).any()
    for table,key,index in [(d,'capacity',(2,1,0)),(d,'rows',(0,8)),(d,'ends',(-1,1)),
                             (d,'mass',2),(d,'discarded',(0,2)),(c,'rows',(0,5)),
                             (a,'draws',0)]:
        old=table[key][index].clone()
        table[key][index]+=1
        try:
            verify(0,a,d,c,n)
        except (AssertionError,IndexError,ValueError):
            pass
        else:
            raise AssertionError(key)
        table[key][index]=old
    return meta


if __name__=='__main__':
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        m=example(Path(folder))
    print('SCORE_AUDIT_OK',m['events'],m['copies'],m['max_path'],m['starts'])

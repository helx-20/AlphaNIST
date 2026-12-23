"""Compare a differently implemented CPU replay with the training sampler and challenge its inputs."""
import numpy as np
import torch

from catalog_memory import Ledger,Prior,calendar
from catalog_proof import Check,advance,same,schedule
from global_replay import reconstruct
from pool_catalog import SIZE,WIDTH
from pool_split import plan


def splits():
    rng=torch.Generator().manual_seed(418)
    for quota in (50,200):
        for _ in range(5):
            n=WIDTH
            weight=torch.tensor([.25,.5,1.,1.,1.,4/3]).repeat((n+5)//6)[:n]
            unit=(12*weight).round().long().numpy()
            age=torch.randint(10,(n,),generator=rng)
            task=torch.randint(5,(n,),generator=rng)
            score=torch.randint(64,(n,),generator=rng).double()/64.
            a=plan(task,age,weight,score,rng,quota=quota)
            _,idx,fan,src,g=reconstruct(score.numpy(),age.numpy(),unit,a.drop.flatten().numpy(),quota)
            for x,y in ((idx,a.src),(fan,a.fan),(src,a.src[a.owner]),(g[:,0],a.dst),(g[:,1:],a.keep)):
                np.testing.assert_array_equal(x,y.numpy())


def coreset():
    random=np.random.default_rng(834)
    for size in [64,439,4096]:
        for tied in [False,True]:
            original=random.integers(8,size=size)/8 if tied else random.random(size)
            state=Prior(original)
            other=np.zeros((4,size))
            laws=[np.full(size,1./size)]
            for j,t in enumerate(calendar(5000)):
                local=random.integers(64,size=(2,2,size))
                local[:,0]+=local[:,1]
                if not j:
                    local[1]=0
                score,entry=state.advance(t,local,laws[-1],laws[-2] if j else None)
                q,stats,terms=advance(original,other,entry['decay'],local,laws)
                same(score/score.sum()*.5+.5/size,q)
                same(state.seen,other)
                for k,v in stats.items():
                    same(v,entry['bands'][k])
                same(terms.sum(1),entry['totals'])
                laws.append(q)


def edges():
    assert tuple(schedule('histlight',5000))==calendar(5000)
    assert schedule('flatplain',5000)==[]
    g=torch.Generator().manual_seed(501)
    edges=(512,1024)
    tracker=Ledger(edges,SIZE,WIDTH,'cpu')
    pending=[]
    for t in (110,162,163,400,511,512,513,673,674,675,800,1012):
        root=torch.randint(max(0,t-349),t+1,(WIDTH,),generator=g)*WIDTH+torch.arange(WIDTH)
        slots=torch.randint(0,SIZE,(WIDTH,),generator=g)
        units=torch.tensor([12,6,3,16]*1024)
        done=torch.rand(WIDTH,generator=g)<.55
        bad=done&(torch.rand(WIDTH,generator=g)<.38)
        tracker.observe(root,slots,units.float()/12,done,bad)
        pending.append((t,np.flatnonzero(done),np.flatnonzero(bad),None,root.numpy(),slots.numpy(),units.numpy(),None,None))
    evidence=[dict(local=tracker.at(i).long()) for i in range(2)]
    instance=Check(dict(ends=edges,history=[evidence,[]]),66)
    for v in pending:
        instance.compare(*v)
    instance.finish()
    evidence[1]['local'][1,0,8]+=1
    try:
        instance.finish()
    except AssertionError:
        return
    raise AssertionError('Changed branch mass was accepted')


if __name__=='__main__':
    torch.set_num_threads(2)
    splits()
    coreset()
    edges()
    print('CATALOG_PROOF_OK tied ranks, split quotas, 900-update half-life, lineage boundaries')

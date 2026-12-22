"""Independent per-ticket priority and root weight checks over repeated forks."""
import torch
from score_split import State,rule,choose


def run(method,divisor,damp):
    n=512
    rng=torch.Generator().manual_seed(220024)
    fork=torch.Generator().manual_seed(92145)
    t=torch.randint(5,(n,),generator=rng)
    w=torch.ones(n)
    age=torch.zeros(n,dtype=torch.long)
    root=torch.arange(n)
    expected=torch.zeros(128*n,dtype=torch.float64)
    closed=torch.zeros_like(expected)
    state=State(n,'cpu',method)
    state.cut.fill_(.03125)
    assert rule(method)==(divisor,damp)
    repeats=0
    for i in range(128):
        # Includes exact ties and half-integer thresholds.
        score=torch.randint(33,(n,),generator=rng)/32.
        if i%8>=4:
            score[torch.rand(n,generator=rng)>.05]=0
        pre=fork.get_state()
        p=state.plan(t,age,score,fork)
        if method=='score':
            old=choose(t,age,state.path,score,torch.Generator().set_state(pre),state.cut,state.ordinal)
            assert all(torch.equal(x,y) for x,y in zip(old,p))
        tickets=[[] for _ in range(5)]
        lanes=zip(t.tolist(),age.tolist(),state.path.tolist(),score.tolist())
        step=[1]*n
        allowed=[1]*n
        for j,(task,a,d,c) in enumerate(lanes):
            if not a:
                continue
            if damp:
                c/=d
            for k in range(2,9):
                value=c/(k-.5)
                if value<.03125:
                    break
                step[j]=k
                if k*d<=32:
                    allowed[j]=k
                    tickets[task].append((-value,j,k))
        assert step==p.request.tolist() and allowed==p.eligible.tolist()
        grant=torch.ones_like(age)
        for task,queue in enumerate(tickets):
            slots=int(((age==0)&(t==task)).sum())
            chosen=sorted(queue)[:slots//divisor]
            assert (p.resets[task],p.granted[task],p.required[task])==(slots,len(chosen),len(queue))
            for _,j,k in chosen:
                assert int(grant[j])==k-1
                grant[j]=k
        assert torch.equal(torch.where(grant>1)[0],p.src.sort().values)
        assert torch.equal(grant[p.src],p.fan)
        repeats+=int((state.path[p.src]>1).sum())
        fresh=age==0
        fresh[p.dst]=False
        root[fresh]=i*n+torch.where(fresh)[0]
        src=p.src[p.owner]
        assert len(p.dst.unique())==len(p.dst) and (t[src]==t[p.dst]).all()
        state.transfer(t,w,age,p)
        root[p.dst]=root[src]
        for task in range(5):
            mask=fresh&(t==task)
            if mask.any():
                z=float(p.resets[task])/int(mask.sum())
                expected[root[mask]]=z
                assert torch.allclose(w[mask],torch.full_like(w[mask],z))
                assert abs(w[mask].double().sum()-p.resets[task])<1e-5
        age+=1
        done=torch.rand(n,generator=rng)<.19
        closed.index_add_(0,root[done],w[done].double())
        active=closed.clone().index_add_(0,root[~done],w[~done].double())
        assert (expected-active).abs().max()<3e-7
        state.reset(done)
        w[done]=1
        age[done]=0
        t[done]=torch.randint(5,(int(done.sum()),),generator=rng)
    assert repeats>10
    print('VARIANT_MASS_OK',method,repeats)


if __name__=='__main__':
    torch.set_num_threads(1)
    run('score',2,False)
    run('quarter',4,False)
    run('mass',2,True)
    run('thin',4,True)

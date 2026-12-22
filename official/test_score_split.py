"""CPU parity with an explicit marginal-ticket loop and the capacity study."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from score_split import State,scales,LIMIT,FAN
from score_capacity import WARM,RANK
from state_risk import load,digest


def explicit(task,age,path,score,cut):
    n=len(task)
    answer=np.ones(n,dtype=int)
    need=np.ones(n,dtype=int)
    cap=np.ones(n,dtype=int)
    for k in range(5):
        ids=np.flatnonzero(task==k)
        room=int((age[ids]==0).sum())//2
        tickets=[]
        for i in ids:
            if not age[i]:
                continue
            for j in range(1,FAN):
                priority=float(score[i])/(j+.5)
                if priority>=cut[k]:
                    need[i]+=1
                    if path[i]*(j+1)<=LIMIT:
                        cap[i]+=1
                        tickets.append((-priority,i,j))
        for _,i,j in sorted(tickets)[:room]:
            assert answer[i]==j
            answer[i]+=1
    return answer,need,cap


def random_test():
    rng=np.random.default_rng(20961)
    gen=torch.Generator().manual_seed(7924)
    for it in range(100):
        n=int(rng.integers(1,450))
        x=State(n,'cpu')
        task=torch.tensor(rng.integers(0,5,n),dtype=torch.long)
        age=torch.tensor(rng.integers(0,it%10+1,n))
        if it%10==1:
            age.fill_(1)
        score=torch.tensor(rng.choice([0.,.1,.37,1.],n)) if it%2 else torch.rand(n,generator=gen)
        path=x.path
        path[age>0]=torch.randint(1,33,(int((age>0).sum()),),generator=gen)
        x.base[age>0]+=torch.rand(int((age>0).sum()),generator=gen)
        w=x.base/path
        old=w.double().clone()
        start=400-age
        args=[a.numpy() for a in (task,age,path,score)]
        answer,needed,eligible=explicit(*args,scales())
        g=gen.get_state()
        p=x.plan(task,age,score,gen)
        got=torch.ones_like(path)
        got[p.src]=p.fan
        assert np.array_equal(answer,got.numpy())
        assert np.array_equal(needed,p.request.numpy()) and np.array_equal(eligible,p.eligible.numpy())
        changed=score.clone()
        changed[age==0]=1.-changed[age==0]
        alt=x.plan(task,age,changed,torch.Generator().set_state(g))
        assert all(torch.equal(a,b) for a,b in zip(p,alt,strict=True))
        assert len(p.dst.unique())==len(p.dst) and torch.equal(task[p.dst],task[p.src][p.owner])
        assert (p.granted*2<=p.resets).all() and (path[p.src]*p.fan<=LIMIT).all()
        x.transfer(task,w,start,p)
        assert torch.equal(start[p.dst],start[p.src][p.owner])
        assert (path<=32).all() and (path>=1).all()
        for t in range(5):
            m=task==t
            torch.testing.assert_close(w[m].double().sum(),old[m].sum(),rtol=1e-7,atol=1e-6)
        x.reset(age==0)
        assert (x.path[age==0]==1).all() and (x.base[age==0]==1).all()


def nested():
    n=128
    task=torch.zeros(n,dtype=torch.long)
    age=task.clone()
    age[0]=1
    x=State(n,'cpu')
    gen=torch.Generator().manual_seed(14)
    w=torch.ones(n)
    last=1-age
    score=age.float()
    for fan in (8,4,1):
        p=x.plan(task,age,score,gen)
        assert len(p.dst)==fan-1
        x.transfer(task,w,last,p)
        assert (w>=1/32).all() and (w<=2).all()
        age[p.dst]=1
        score[p.dst]=0.
        assert abs(float(w[age>0].sum())-1)<1e-7
        fresh=age==0
        x.reset(fresh)
        w[fresh]=1.
    assert x.path[0]==32
    # One and zero resets never supply a spare destination.
    age.fill_(1)
    score.fill_(1.)
    for a in [0,1]:
        age[-1]=a
        assert not len(x.plan(task,age,score,gen).dst)


def replay(root):
    p=root/'balanced20/rank53/rank.pt'
    assert digest(p)==RANK
    d=load(p)
    rows=d['rows'][WARM:]
    x=State(rows.shape[1],'cpu')
    task=d['cells'][rows[:,:,1].long()]%5
    hist=torch.zeros(FAN+1,dtype=torch.long)
    gen=torch.Generator().manual_seed(710900)
    q=torch.zeros(3,dtype=torch.long)
    for t,z in zip(task,rows,strict=True):
        plan=x.plan(t,z[:,2].long(),z[:,-1],gen)
        actual=torch.ones_like(t)
        actual[plan.src]=plan.fan
        hist+=torch.bincount(actual[z[:,2]>0],minlength=FAN+1)
        q+=torch.stack((plan.resets.sum(),plan.required.sum(),plan.granted.sum()))
    chosen=json.loads(Path(__file__).with_name('scoreSweep53.json').read_text())['chosen']
    assert hist[1:].tolist()==chosen['distribution']
    assert q.tolist()==[chosen[k] for k in ('resets','requested','issued')]
    print('SCORE_REPLAY_OK',q.tolist(),hist[1:].tolist())


if __name__=='__main__':
    torch.set_num_threads(1)
    random_test()
    nested()
    if len(sys.argv)>1:
        replay(Path(sys.argv[1]))
    print('SCORE_SPLIT_OK')

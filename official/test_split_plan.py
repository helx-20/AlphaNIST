import torch
from split_plan import plan,transfer

def test():
    gen=torch.Generator().manual_seed(218)
    task=torch.arange(500)%5
    age=torch.arange(500)%32
    score=torch.rand(500,generator=gen)
    w=torch.ones(500)
    last=100-age
    for _ in range(10):
        prev=w.clone()
        a,b,c=plan(task,age,w,score,gen)
        assert len(torch.unique(torch.cat((a,b,c))))==3*len(a)
        assert (task[a]==task[b]).all() and (task[b]==task[c]).all()
        assert (score[a]>=score[b]).all() and (score[a]>=score[c]).all()
        for x in (a,b,c):
            assert (age[x]>0).all() and (w[x]==1).all()
        transfer(w,last,a,b,c)
        assert (last[a]==last[b]).all()
        for i in range(5):
            assert w[task==i].sum()==prev[task==i].sum()
        done=torch.rand(500,generator=gen)<.5
        age+=1
        age[done]=0
        w[done]=1
    task=torch.zeros(10,dtype=torch.long)
    chosen=0
    for _ in range(500):
        a,b,c=plan(task,task+1,torch.ones(10),torch.arange(10),gen)
        assert a.item()==9 and {b.item(),c.item()}=={0,1}
        chosen+=c.item()
    assert 200<chosen<300

if __name__=='__main__':
    test()

"""Check all positive quotas, every phase, actual minibatch order and weights on CPU."""
from itertools import product
import os
from types import SimpleNamespace
import torch
import clean_twenty as tw


def test():
    torch.set_num_threads(1)
    torch.manual_seed(188)
    all_n=torch.tensor([v for v in product(range(1,18),repeat=4) if sum(v)==20])
    assert all_n.shape==(969,4)
    a=all_n.repeat_interleave(20,dim=0)
    b=torch.arange(20).repeat(len(all_n)).unsqueeze(1)
    index=tw.schedule(a,b)
    t=torch.nn.functional.one_hot(index,4).reshape(len(all_n),20,20,4)
    assert torch.equal(t.sum(1),all_n[:,None,:].expand(-1,20,-1))
    for epoch in range(5):
        hist=t[:,:,epoch*4:(epoch+1)*4].sum(2)
        assert ((5*hist-all_n[:,None,:]).abs()<5).all()
    x=torch.randn(1000,4,dtype=torch.float64).square()
    x[:4]=torch.eye(4)
    x[4]=0.
    x[5:99,2]=0.
    x[99]=1.
    x[100]=1.e-250
    x[101]=1.e240
    z=tw.allocate(x)
    for i in (4,99,100,101):assert z[i].tolist()==[5]*4
    for i in range(4):assert z[i,i]==17
    opt=(x[:,None,:]/all_n).sum(2).amin(1)
    torch.testing.assert_close((x/z).sum(1),opt,rtol=1.e-12,atol=0)
    # The first-order identity for arbitrary vector rows holds for all 20 positions.
    row=torch.randn(len(all_n),4,8,dtype=torch.float64)
    mean=(t.double()*5/all_n[:,None,None,:]).mean(1)
    torch.testing.assert_close(mean@row,row.mean(1,keepdim=True).expand(-1,20,-1),rtol=1.e-12,atol=1.e-13)
    print('QUOTAS',len(all_n),len(x),len(a))


def pipeline():
    from pathlib import Path
    import risk_draw
    if Path(risk_draw.__file__).parent.name!='core':
        raise AssertionError('run the integration test against the built core')
    from risk_coverage import Coverage
    os.environ['CLEAN_METHOD']='rows'
    W=16
    s=SimpleNamespace(training_type='rl',num_transitions_per_env=32,num_envs=W,device='cpu',Batch=SimpleNamespace)
    n=32*W
    state=torch.arange(n).reshape(32,W,1)
    for key in ('observations','actions','values','advantages','returns','actions_log_prob'):setattr(s,key,state)
    s.distribution_params=(state,state)
    cov=Coverage(s,Path('/no_file_required_153'),True)
    d=risk_draw.RiskDraw(s,910080,coverage=cov,loss=True)
    d.alg=SimpleNamespace(actor=None,entropy_coef=.006)
    before=tw.measure
    try:
        def mock(actor,s,groups,w,entropy):
            norm=(groups%11).double()*w[groups]
            return torch.diag_embed(norm.square())
        tw.measure=mock
        w=((torch.arange(n)%17+1)/11.).float()
        u=torch.arange(n)%7==0
        for i in range(32):
            slot=state[i,:,0]
            cov.record(i+1,slot,u[slot],u[slot])
            d.record(slot,w[slot],u[slot])
        batches=list(d.batches(4,5))
        assert len(batches)==20 and d.total==5*n and d.cursor==0
        total=torch.zeros(n,dtype=torch.float64)
        hit=torch.zeros(n,dtype=torch.long)
        for batch in batches:
            ids=batch.actions.flatten()
            assert len(ids)==n//4 and len(ids.unique())==len(ids)
            total[ids]+=batch.loss_weight.double()
            hit[ids]+=1
        torch.testing.assert_close(total,5*w.double(),rtol=1.e-7,atol=0)
        assert torch.equal(d.all_passes[0][:17],torch.bincount(hit,minlength=18)[1:])
        assert torch.equal(d.all_passes[0][17:34],torch.bincount(hit[u],minlength=18)[1:])
        assert d.counts[:,1].sum()==hit[u].sum() and d.trace[-1][2]==u.sum()
        assert abs(float(d.trace[-1][1]-d.trace[-1][3]))<1.e-10
        assert cov.steps[0][1]==n and cov.steps[0][0]==d.ledger[0][3]
        assert len(d.ledger)==len(d.all_passes)==1
        print('MINIBATCHES',len(batches),n,int(hit.min()),int(hit.max()),float((total-5*w.double()).abs().max()))
    finally:
        tw.measure=before


if __name__=='__main__':
    test()
    if os.environ.get('CLEAN_VERSION'):pipeline()

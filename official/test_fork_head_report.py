import torch
from cycle_rule import select,lengths,length_fit,FULL,REF
from fork_head import merit
from fork_head_report import rank


def main():
    torch.set_num_threads(2)
    torch.manual_seed(707)
    v=torch.rand(FULL)
    p=torch.rand(FULL)
    o=torch.randperm(FULL)
    w=.001+torch.rand(FULL)*2.
    tables={32:length_fit(v,p,torch.randint(1,319,(FULL,)))}
    est=lengths(tables[32],v,p)
    y=torch.rand((FULL,2),dtype=torch.double)*120.+1.
    head=merit(y,w)
    panel=dict(x=torch.randn(FULL,294),v=v,p=p,order=o,origin=w,estimate=est,y=y,score=head)
    for k in (0,1,19,24,130,FULL-2*REF):
        a=torch.zeros(FULL,dtype=torch.bool)
        a[o[2*REF:2*REF+k]]=True
        ref=select(o,a,w,p,p,est,learned=head)
        n,ids,dst,use=rank(dict(panel,active=a),tables,32)
        assert n==ref.eligible
        for b,c in [(ids,ref.source),(dst,ref.destination),(use,ref.use)]:
            assert torch.equal(torch.from_numpy(b),c)
    for key,bad in [('score',head*1.01),('estimate',est+1.),('order',o*0)]:
        try:
            rank(dict(panel,active=a,**{key:bad}),tables,32)
            raise ValueError('bad panel')
        except AssertionError:
            pass
    print('full independent order, quota, membership, duration and score checks passed')


if __name__=='__main__':
    main()

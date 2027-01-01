"""CPU integrity tests for row resampling ledgers without any physics dependencies."""
import copy
import torch
import clean_review as r


def check(block):
    try:block()
    except (AssertionError,ValueError,IndexError):return
    raise AssertionError('damaged record accepted')


def test():
    torch.set_num_threads(1)
    # Two complete episodes, one of them a failure; one ends exactly at cutoff.
    w=torch.tensor([1.,.25,1.5])
    roots=torch.tensor([0,1])
    slots=torch.tensor([1,2])
    ends=torch.tensor([3*r.W,31*r.W+1])
    counts=torch.zeros(r.S,8,dtype=torch.long)
    counts[1,2:4]=1
    rows=torch.tensor([[3*r.W,0,1,1,.25,.125,2]],dtype=torch.float64)
    cov=dict(fields='index root slot safety weight normalized_weight draw_multiplicity'.split(),
             n=r.W,loss=True,rows=rows,ticks=r.T,step_draws=torch.tensor([[r.N-1,r.N,1]]))
    args=roots,slots,ends,w,counts,{}
    a=r.failures(cov,args,1,True)
    assert a['failure_multiplicity']==[0,0,1,0,0] and a['sampled_weighted_failures']==.25
    check(lambda:r.failures(cov,args,1,False))
    for j,new in enumerate([r.W,1,2,0,.5,.25,3]):
        b=copy.deepcopy(cov)
        b['rows'][0,j]=new
        check(lambda:r.failures(b,args,1,True))
    tab=dict(tick=32,summary={1:torch.tensor([8.,2.,.4,r.N-1,1,.05,.85,1.e10],dtype=torch.float64)})
    x=r.measures(tab,cov,1,True)
    m=r.totals([x,x],True)['overall']
    assert (m['uniform'],m['norm'],m['reduction'],m['full_error_est'])==(4.,1.,.75,.2)
    for j,new in enumerate([0.,8.01,-.01,r.N-2,2,.04,.89,float('nan')]):
        b=copy.deepcopy(tab)
        b['summary'][1][j]=new
        check(lambda:r.measures(b,cov,1,True))
    print('CLEAN_REVIEW_OK',16)


if __name__=='__main__':test()

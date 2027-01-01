"""Full-size synthetic audits for both GPU counts plus a set of negative cases."""
import copy
import sys
import torch
from global_quota import quota,metrics
from global_reconcile import N,failures,measures,totals
from clean_review import R

def broken(f,*args):
    try:
        f(*args)
    except (AssertionError,IndexError,RuntimeError):
        return
    raise AssertionError('corruption accepted')

def test(r):
    assert r==R
    torch.set_num_threads(2)
    torch.manual_seed(971731)
    rows=[]
    for rank in range(r):
        a=torch.randn(N//4,4,6,dtype=torch.float64)
        g=a@a.mT
        v=g.diagonal(dim1=1,dim2=2).flatten()
        c=quota(v,2*r)
        w=.01+torch.rand(N)*1.99
        ix=torch.arange(N)[::37]
        ix=ix[(ix//4096)==0]
        # Deliberately use only 1-step completions on distinct lanes for this unit test.
        safe=(ix%2==0).long()
        flag=torch.stack([ix,ix,ix,safe,w[ix].double(),(10/r)*w[ix].double()/c[ix],c[ix]],1)
        tab=torch.zeros(N,4,dtype=torch.long)
        tab[ix,2]=1;tab[ix,3]=safe
        inputs=ix,ix,ix,w,tab,{}
        cov=dict(fields=['index','root','slot','safety','weight','normalized_weight','draw_multiplicity'],
            loss=True,ticks=32,n=4096,rows=flag,step_draws=torch.tensor([[N,N*10//r,int((c>1).sum())]]))
        counts=torch.bincount(c,minlength=21)[1:]
        energy=torch.zeros(21,dtype=torch.float64).scatter_add_(0,c,v)[1:]
        m=torch.cat([counts,torch.bincount(c[ix],minlength=21)[1:],energy,metrics(g,c,2*r),torch.tensor([0.,7.])])
        doc=dict(tick=32,ranks=r,stats=m[None])
        failures(cov,inputs,1,r)
        rows.append(measures(doc,cov,1,r))
        if rank==0:
            for j in (0,7,20,39,45,55,60,61,65,66,67,68,69,70,71,73,74):
                d=copy.deepcopy(doc)
                d['stats'][0,j]+=1.e10
                if j==66:d['stats'][0,j]=-1
                broken(measures,d,cov,1,r)
            for j in range(7):
                q=copy.deepcopy(cov);q['rows'][0,j]+=.9
                broken(failures,q,inputs,1,r)
            broken(measures,doc,cov,1,6-r)
    data=totals(rows)
    assert sum(data['failures'])==len(ix)*r
    assert sum(data['uses'])==N*r and data['batch_rows']==65536
    assert sum(x*y for x,y in enumerate(data['uses'],1))==65536*20
    print('PASS',r,'25 negative cases',data['upper'][:2])

if __name__=='__main__':
    test(int(sys.argv[1]))

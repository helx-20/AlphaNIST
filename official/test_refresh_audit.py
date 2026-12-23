"""Check cohort edges, weighted siblings, failure identities and worker agreement."""
import torch
from refresh_audit import reconcile, events
from refresh_samples import Cohort,META
from risk_coverage import FIELDS


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('bad record accepted')


def test():
    n=4
    c=Cohort(400,40,10)
    cells=torch.arange(8192)%35
    m=torch.tensor([[44,40,8,2,1,1,6,3],[48,40,8,3,0,0,6,3],
                    [165,165,12,1,0,1,16,2],[1594,198,2,350,139,2,12,2]],dtype=torch.int32)
    # Last possible tick of a start at 49 is (49+350)-1.
    x=dict(meta=m,fields=META,at=c.at,x=torch.zeros(4,294))
    r=torch.tensor([[39,39,1,1,1,1,1],[44,40,8,1,.5,.5,0],
                    [165,165,12,1,float(torch.tensor(4/3)),1.4,2],
                    [204,200,3,1,1,1,1],[1594,198,2,0,1,1,1]],dtype=torch.float64)
    proof=dict(loss=True,fields=FIELDS,ticks=c.at,n=n,rows=r)
    assert reconcile(x,proof,cells,c,n)==dict(checked=4,failures=3,safety=2,copies=1,held=2)
    for field in range(5):
        b=r.clone()
        b[2,field]+=1
        reject(reconcile,x,dict(proof,rows=b),cells,c,n)
    reject(reconcile,x,dict(proof,rows=r[:-1]),cells,c,n)
    reject(reconcile,x,proof,cells+1,c,n)
    args=(['p','a','b'],['s','j'],[512,1024])
    lines=['REFRESH_START 1 p 512 1024','REFRESH_START 0 p 512 1024',
           'REFRESH_FIT 512','REFRESH_READY 1 512 a s','REFRESH_READY 0 512 a s',
           'REFRESH_FIT 1024','REFRESH_READY 0 1024 b j','REFRESH_READY 1 1024 b j',
           'REFRESH_DONE 1 a b','REFRESH_DONE 0 a b']
    events(lines,*args)
    reject(events,lines[:-1],*args)
    reject(events,lines[:3]+lines[5:8]+lines[3:5]+lines[8:],*args)
    reject(events,lines,args[0],['x','j'],args[2])


if __name__=='__main__':
    test()
    print('REFRESH_AUDIT_OK')

"""Synthetic split failures under a common root and altered tape/weight rejection."""
import numpy as np
import torch
from pool_catalog import WIDTH
from pressure_report import weighted
from test_seed_selection import reject
from twins_report import live_sets


def run():
    # Four branches of one source terminate on different lanes in the first step after a split.
    at=np.array([1,0,*[9*WIDTH+j for j in range(4)]])
    slots=np.array([1,0,2,3,4,2])
    tasks=np.arange(5)
    p=q=np.full(5,.2)
    rows=torch.tensor([[1,1,1,1,8*WIDTH+j,.25] for j in range(4)],dtype=torch.float64)
    m=np.zeros((5,10))
    m[1,[2,3,7,8]]=[4,4,1,1]
    def check(r,divisor=50):
        return weighted(r,m,at,slots,tasks,p,q,divisor)
    a=check(rows)
    assert a['multiplicity'].tolist()==[0,0,0,1] and a['distinct'].sum()==1
    assert a['path_square']==.25 and a['root_square']==1.
    reject(lambda:check(rows,0))
    for col,bad in enumerate([0,2,2,0,8*WIDTH+1,.125]):
        z=rows.clone()
        z[0,col]=bad
        reject(lambda:check(z))
    d=np.zeros((8,3,15))
    d[:,:,:2]=1
    d[2,1,5:7]=1
    d[2,1,1]=0
    d[3:,1,:2]=0
    before,after=live_sets(d)
    assert before.sum()==19 and after.sum()==18
    d[4,1,0]=1
    reject(lambda:live_sets(d))
    print('PRESSURE_OK')


if __name__=='__main__':
    run()

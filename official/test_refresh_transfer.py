"""Boundary checks for the two non-training diagnostics."""
import numpy as np
import torch
from refresh_transfer import metrics,overlap,periodic
from refresh_fit import quality


def check():
    # Two paths per task: lengths one and three. Equal total weight for each path.
    n=10
    lengths=np.tile([1,3],5)
    tasks=np.arange(n)//2
    index=np.repeat(np.arange(n),lengths)
    x=torch.randn(4,5,3,generator=torch.Generator().manual_seed(49))
    d=dict(t=np.arange(20)//5,l=np.arange(20)%5,index=index,length=lengths,task=tasks,
           safety=(np.arange(n)%3==1),timeout=(np.arange(n)%3==2))
    y=torch.tensor(d['safety'].astype(int)+2*d['timeout'])[index]
    a=metrics(x,d)
    b=quality(torch.nn.Identity(),x.flatten(0,1),y,torch.tensor(1./lengths[index]),torch.tensor(tasks[index]))
    assert a==b
    # A high-scoring lane outside the cohort keeps its position in the ranking.
    lanes=500
    tape=torch.zeros(1,lanes,6,dtype=torch.long)
    tape[0,:,1]=torch.arange(lanes)
    tape[0,:,2]=2
    cells=torch.arange(lanes)%5
    rank=torch.zeros(1,lanes)
    rank[0,0]=1
    rank[0,5]=.5
    d=dict(t=np.asarray([0,0]),l=np.asarray([5,1]),index=np.asarray([0,1]),
           task=np.array([0,1]),safety=np.array([True,False]),timeout=np.array([False,True]))
    p,first=periodic(d,tape,cells,rank,[0])
    assert p['cohort']['total']==[0,1,1] and p['cohort']['eligible']==[0,1,1]
    assert p['all_lanes']==5 and first.tolist()==[False,True]
    rank[0,0]=0
    q,last=periodic(d,tape,cells,rank,[0])
    assert last.tolist()==[True,True]
    diff=overlap(first,last,torch.tensor([1,2]))
    assert diff['both']==[0,0,1] and diff['updated_only']==[0,1,0]
    # No eligible opening if the only instant was at age zero.
    tape[0,5,2]=0
    r,_=periodic(d,tape,cells,rank,[0])
    assert r['cohort']['eligible']==[0,0,1] and r['cohort']['total']==[0,1,1]
    print('REFRESH_TRANSFER_OK')


if __name__=='__main__':
    check()

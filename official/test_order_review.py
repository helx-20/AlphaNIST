"""Direct unequal-length and single-bit comparison checks. No simulator or training run."""
import torch
import numpy as np
import itertools
from order_review import compare,pairwise,reduce_pair,engine_checks


def check_reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('failure was not detected')


def short(sz,fail,kind,when):
    m=len(sz)
    n=sum(sz)
    x=torch.tensor(sz,dtype=torch.int64)
    f=torch.tensor(fail,dtype=torch.bool)
    y=torch.zeros((m,6),dtype=torch.bool)
    y[:,4]=~f
    y[:,2]=f
    v=dict(length=x,path=torch.zeros(n,21),aux=torch.zeros(n,15),eps=torch.zeros(n,8),mu=torch.zeros(n,8),
           start=torch.zeros(m,13),raw=torch.zeros(m,8),y=y)
    v['path'][x.cumsum(0)[f]-1,7]=60.
    if kind:
        for k,(a,j) in enumerate(zip(sz,when,strict=True)):
            if j==0 or j>a:
                continue
            t=sum(sz[:k])+j-1
            if kind in ('state','both'):
                v['path'][t,3]=1.
            if kind in ('action','both'):
                v['aux'][t,7]=1.
                if j==1:
                    v['raw'][k,0]=1.
    v.update({k:torch.ones(1) for k in ['slots','limit','q','bound','scale','friction']})
    v.update({k:0 for k in ['bank','draw','block','seed','j','noise']})
    return v


def test():
    total=0
    for i,j,k in itertools.product(range(1,6),range(1,6),range(6)):
        for kind in ('state','action','both'):
            a=short([1,i,2],[0,0,1],None,None)
            b=short([1,j,2],[0,1,1],kind,[0,k,0])
            if i<j and (not k or k>i or kind=='action'):
                check_reject(lambda:compare(a,b))
                continue
            r=compare(a,b)
            z=reduce_pair(r,np.ones(3,dtype=bool))
            assert z['flip']==1 and z['both']==1 and z['duration']==int(i!=j)
            assert z['same']==2 and z['changes']==1
            assert r['command'][1]==(k if kind!='state' and 0<k<=min(i,j) else 0)
            assert r['early'][1]==(k if 0<k<=min(i,j) else j)
            assert z['first_force']==int(j==1)
            assert z['before']==int(kind=='state' or k==0 or k>min(i,j))
            total+=1
    t=short([1,2,3,2],[1,1,0,0],None,None)
    q=compare(t,t)
    assert reduce_pair(q,q['flip'])['n']==0 and reduce_pair(q,~q['flip'])['same']==4
    for k in ('q','eps','slots','limit','bound','scale','friction'):
        check_reject(lambda:compare(t,{**t,k:t[k]+.25}))
    x=np.array([0,0,1,1,0,0,1],bool)
    y=np.array([1,1,0,1,0,1,0],bool)
    assert pairwise(x,y)==dict(old=3,new=4,both=1,fixed=2,added=3,delta=1)
    eng={a+s:dict(engine=dict(mode=int(a=='d'),mask=[int(a!='n')]*2,bit=1)) for a in 'nsd' for s in '12'}
    engine_checks(eng)
    for k in eng:
        check_reject(lambda:engine_checks({**eng,k:dict(engine=dict(mode=3,mask=[0,0],bit=1))}))
    print('OK',total,'aligned comparisons, empty flips, invalid pairings, flag mismatches')


if __name__=='__main__':
    test()

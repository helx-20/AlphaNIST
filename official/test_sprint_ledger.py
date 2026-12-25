"""Check the earliest eligible tick and all cap settings separately from the real jobs."""
from copy import deepcopy
import numpy as np
from sprint_ledger import audit,CENTER,PARENT,OLD,NEW
from renew_traffic import summarize,W,check_origins
from renew_binary import ledger
from renew_gate import audit as capacity


def reject(fn,*args,**kwargs):
    try:
        fn(*args,**kwargs)
    except AssertionError:
        return
    raise RuntimeError('invalid entry accepted')


def test():
    row=dict(parent=PARENT,start=PARENT,age=72036,updates=36,entropy_on=36,entropy_off=0,
             arm='tree',rule='price',center=CENTER,fit=NEW,ranks=[dict(seed=74),dict(seed=75)],solver_faults=0)
    for k in (5,10,20,40):
        budget=np.array([[90,100,k,k],[36,9,min(8,k),4],[50,1,k,0],[30,50,0,0]])
        mark=capacity(budget,True,limit=k)
        assert mark['nominal']==4*k and mark['chosen']==k+4
        assert mark['vetoes']==min(25,k)
        reject(capacity,budget,False,limit=k)
        a=dict(row,limit=k)
        audit(a,'sprint',74,36,k)
        reject(audit,dict(a,fit=OLD),'sprint',74,36,k)
        reject(audit,a,'price',74,36,k)
        reject(audit,a,'sprint',74,36,k+1)
    q=([3,4],'B',[[10,2,3],[11,3,4]])
    data={'plain':([1,2],'A',[[10,1,2],[11,2,3]]),'price':q,'sprint':([5,6],'C',[[10,4,0],[11,9,0]])}
    check_origins(data,76)
    reject(check_origins,dict(data,sprint=q),76)
    bad=deepcopy(data)
    bad['sprint'][2][1][0]+=1
    reject(check_origins,bad,76)
    # At t=8 the source ends after one step, the copy at the last legal step.
    at=np.sort(np.r_[np.arange(W),8*W+1,9*W,350*W+np.arange(1,W)])
    slots=np.zeros(len(at),int)
    w=np.ones(len(at),np.float32)
    logs=np.array([[8,0,1,0,0,0,0,8,w[0].view(np.int32),0,0]],dtype=np.int64)
    failed=np.array([[349*W+1,0,0,0,.5,0,0]])
    args=at,slots,w,np.zeros(1,int),logs,failed,350
    z=ledger(*args,minimum=8,save_age=True)
    assert len(z['at'])==W and z['age'][0]==z['age'].sum()==8
    assert z['actual'].sum()==342 and z['extra'].sum()==171.5 and z['label'][0]==.5
    reject(ledger,*args)
    t=logs,np.ones((1,4)),np.zeros(1,int),at,failed,350,slots
    values=summarize(*t,minimum=8,margin=342,detail=True)[0]
    assert values['steps']==342 and values['original_steps']==1
    assert values['early']==values['copy_only']==1 and values['cross_steps']==318
    reject(summarize,*t)
    reject(summarize,*t,minimum=8,margin=318)
    reject(summarize,*t,minimum=8,margin=341)
    print('sprint accounting passed at t=8, age 350 and four caps')


if __name__=='__main__':
    test()

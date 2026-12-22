"""Replayed commands and second-episode flags must not influence the outcome."""
import torch
from drift_follow import first_terminal,HORIZON
from drift_follow_report import labels,paired,magnitude


def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('bad first episode accepted')


def check():
    x=torch.zeros((HORIZON,8,6),dtype=torch.bool)
    x[0,0:2,2]=True
    x[0,0,4]=True
    x[1,0,4]=True
    x[1,2,1]=True
    x[4,3,3]=True
    x[5,4,2]=True
    x[-1,5:,5]=True
    x[-1,6,4]=True
    x[6,7,4]=True
    length,_=first_terminal(x)
    assert length.tolist()==[1,1,2,5,6,HORIZON,HORIZON,7]
    y=labels(x)
    assert y.sum(0).tolist()==[2,1,1,1,1,2]
    # Successfully rescue lane zero and turn lane seven into a timeout.
    held=x.clone()
    held[0,:2]=False
    held[1,1,2]=True
    held[6,7]=False
    z=paired(y,labels(held))
    assert z['gained']==z['lost']==z['both']==1 and z['neither']==5
    assert z['after_failure']['unsafe_second']==z['after_failure']['clean']==1
    early=x.clone()
    early[1,5,5]=True
    reject(labels,early)
    bad=x.clone()
    bad[:,5]=False
    reject(labels,bad)
    bad[1,5,0]=True
    reject(labels,bad)
    command=torch.zeros(8,8)
    command[:,7]=10
    command[0,0]=1.
    command[3,4]=-1.1
    d=dict(rows={'a':dict(actions=command,flags=x[0]),'a_cap':dict(flags=held[0])},
           bound=torch.ones(7))
    v=magnitude(d,'a',torch.ones(8,dtype=torch.bool))
    assert v['unsafe']['over']==0 and v['other']['over']==1 and v['rescued']==2


if __name__=='__main__':
    check()
    print('DRIFT_FOLLOW_OK')

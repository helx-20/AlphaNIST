"""A close loser can overtake the last funded ticket without changing demand."""
import numpy as np
import torch

from score_priority import replay
from score_split import scales
from score_audit import ScoreAudit


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('corruption undetected')


def run():
    # Two active lanes, two fresh slots, one extra copy available at t=1.
    # Lanes 0 and 1 tie at fan two. Only source 0 gets an extra (lane 2).
    start=np.array([0,1,0,0,1,0,1])
    stop=np.array([1,2,2,1,2,1,2])
    root=np.array([0,0,1,2,0,3,7])
    path=np.array([1,2,1,1,2,1,1])
    times=(start,stop,root,np.zeros_like(start),path)
    cap=np.zeros((2,5,3),int)
    cap[0,0,0]=4
    cap[1,0]=[2,2,1]
    cells=np.array([0])
    disc=np.array([[6,0,0]])
    events=np.array([[1,0,0,0,2,2,2,1,1]])
    c=scales()[0]*2
    scores=torch.tensor([[0.,0.,0.,0.],[c,c,1.,1.]],dtype=torch.float32)
    saved=torch.tensor([[*events[0],float(scores[1,0])]],dtype=torch.float64)
    d=dict(rows=saved,bucket=torch.zeros(2,5,4,dtype=torch.int64),
           requests=torch.zeros(2,5,8,dtype=torch.int64),scores=[(0,2,scores)])
    d['bucket'][0,0,0]=8
    d['requests'][:,0,1]=2
    test=lambda:replay(d,times,cells,cap,events,disc,4,2)
    test()
    scores[1,1]=torch.nextafter(scores[1,1],torch.tensor(1.))
    assert c*1.25>float(scores[1,1])>float(scores[1,0])
    reject(test)
    scores[1,1]=scores[1,0]
    test()
    scores[0,3]=.5
    reject(test)
    scores[0,3]=0.
    d['scores']=[(1,2,scores)]
    reject(test)
    # Retained CPU frames stay immutable when the next chunk reuses device space.
    audit=ScoreAudit(4,'cpu','prefix',3232)
    audit.buffer[1:]=.2
    audit.retain(3200)
    audit.buffer.fill_(.8)
    audit.retain(3232)
    assert [(a,b) for a,b,_ in audit.frames]==[(0,3200),(3200,3232)]
    assert (audit.frames[0][2][1:]==.2).all() and (audit.frames[1][2]==.8).all()
    print('SCORE_PRIORITY_OK')


if __name__=='__main__':
    run()

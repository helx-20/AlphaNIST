"""Synthetic full-lane receipt with multiple births, inactive rows and corrupt alternatives."""
import torch
import numpy as np
from copy import deepcopy
from stream_order import FULL
from stream_read import Journal
from boundary_order import BoundaryOrder,EDGE,REFERENCE
from boundary_check import read,POLICY,PRICE


def sample():
    lane=torch.arange(FULL)
    d={'order':lane,'origin':torch.ones(FULL),'initial_task':torch.zeros(FULL,dtype=torch.long)}
    start=torch.full((FULL,),352,dtype=torch.long)
    start[:4]=torch.tensor([384,382,376,351])
    start[-5:]=torch.tensor([384,384,384,384,416])
    births=[lane,lane+220*FULL,start*FULL+lane,460*FULL+lane,720*FULL+lane]
    reset=torch.cat(births).sort().values
    d.update(resets=torch.stack((reset,torch.zeros_like(reset)),1),uniforms=torch.zeros(len(reset),dtype=torch.double))
    law=(np.ones(1),np.ones(1,dtype=np.float32),np.zeros(1,int))
    j=Journal(d,law)
    a=j.at(EDGE,lane.numpy())
    age=torch.from_numpy(EDGE-j.start[a])
    pred=torch.ones(FULL,2,2,dtype=torch.double)
    pred[770:920,:,0]=101.
    score=pred[:,:,0]-PRICE*pred[:,:,1]
    rule=BoundaryOrder(lane,24100,0,8,source='new8')
    p=rule.choose(EDGE,age,score)
    k=rule.finish()
    q=dict(t=EDGE,src=p.source,dst=p.destination,use=p.membership,ages=p.ages,fresh=p.fresh,k=p.k,
           offset=0,taken=p.taken,pred=pred,scores=score,random=128,value=torch.ones(FULL),
           error=0.,actions=torch.arange(16*k).reshape(k,2,8).float(),
           dist=[torch.ones(k,2,8)]*2,**rule.diag)
    i=lane[:REFERENCE][start[:REFERENCE]>=352]
    m=len(i)
    x=dict(birth=start[i],lane=i,slot=torch.zeros_like(i),steps=460-start[i],
           weight=torch.ones(m),values=torch.ones(m,2,dtype=torch.double))
    dt=torch.where(x['birth']<384,76,0)
    d.update(panels=[q],rng=[128]*24,steps=torch.full((k,2),76),gain=torch.ones(k,2),
             reference=x,after=dt,suffix=(dt[:,None]>0)*torch.ones(m,2))
    r=dict(policy=POLICY,early=8,arms=['high'],backward='highest',births=int((j.on_pool&j.window).sum()),
           refs=m,proof=[],counts=[k],union=k)
    return d,r,j


def checks():
    f,r,j=sample()
    def review(x):
        return read(r,x,j,None,False,np.ones(1))
    x=review(f)
    assert x['fresh']==4 and x['high']==150 and x['tied'] and len(x['pair'])==128
    assert x['base'][0]==638 and x['base'][7]==3323 and len(x['fit'])==637
    assert len(x['low'])==3323-150
    for key in ('src','dst','value','fresh','offset','k','ages','tied','scores','use','random',
                'dist','actions','after','suffix','steps','gain'):
        z=deepcopy(f)
        q=z['panels'][0]
        if key in ('src','dst','ages'):q[key][0]+=1
        elif key in ('fresh','offset','k','random'):q[key]+=1
        elif key=='use':q[key][0,0]=False
        elif key=='tied':q[key]=False
        elif key in ('value','scores','actions'):q[key].view(-1)[0]=float('nan')
        elif key=='dist':q[key][0][0,0,0]=.5
        elif key in ('after','steps','suffix'):z[key].view(-1)[0]+=1
        else:z['gain'][0,0]=float('nan')
        try:review(z)
        except AssertionError:pass
        else:raise AssertionError(key)
    print('boundary tape, true ranks, reserved rows, timing, 17 negative fixtures OK')


if __name__=='__main__':
    checks()

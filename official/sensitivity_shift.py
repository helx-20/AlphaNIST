"""Frozen-policy perturbations. No additional simulator steps, and no post-hoc weight clipping."""
import numpy as np
import os,sys
from pathlib import Path
import torch
from sensitivity_fit import setup
from sensitivity_read import ACT,PLAN,WIDTH,digest,receipt
from sensitivity_model import predict,batch_index,from_shard,basis,distributions
from sensitivity_select import approved,evaluate_card

SEAL='db97db6690b7d8eb2431037992bc4aa872a4357cf1f77c48a4d1a88e6c69af2d'
DESIGN='baa25d33bc2a185e7880c5bb5fb6c0f5e5dd53db18f6b85fa440cb825f66da72'
AMOUNTS=(1,-1,2,-2)
NAMES=('mean','scale','cross')
POLICY=('hold','check')


def offset(linear,length):
    """Budget all rows causally. The last active row gets only the available squared radius."""
    assert linear.shape==(int(length.sum()),8) and linear.dtype==np.float64
    assert (length>=1).all() and (length<=350).all() and np.isfinite(linear).all()
    raw=linear*64.
    q=(raw*raw).sum(1)
    step=np.minimum(q,1./64.)
    start=length.cumsum()-length
    lane=np.repeat(np.arange(len(length)),length)
    t=np.arange(len(raw))-start[lane]
    grid=np.zeros((len(length),int(length.max())+1))
    grid[lane,t+1]=step
    spent=grid.cumsum(axis=1)[lane,t]
    used=np.minimum(step,np.maximum(.25-spent,0.))
    v=raw*np.sqrt(np.divide(used,q,out=np.zeros_like(q),where=q>0.))[:,None]
    cost=(v*v).sum(1)
    total=np.add.reduceat(cost,start)
    assert cost.max()<=1./64.+2.e-15 and total.max()<=.25+2.e-14
    np.testing.assert_allclose(total,np.minimum(np.add.reduceat(step,start),.25),rtol=0.,atol=2.e-14)
    return v,total


def record(length,failed,pred,linear,phi,epsilon):
    assert len(length)==len(failed) and phi.shape==(len(pred),3)
    assert (failed==failed.astype(bool)).all() and epsilon.shape==linear.shape
    resid=pred-np.repeat(failed,length)
    dot=(resid[:,None]*phi).sum(axis=0)
    gain=2.*dot-(phi*phi).sum(axis=0)
    summed=phi.sum(axis=1)
    direct=(summed*(2.*resid-summed)).sum()
    interaction=((phi*phi).sum(axis=1)-summed**2).sum()
    assert abs(float(gain.sum()+interaction-direct))<1.e-9
    v,cost=offset(linear,length)
    start=length.cumsum()-length
    h=np.add.reduceat((v*epsilon).sum(1),start)
    details=[]
    for a in AMOUNTS:
        x=a*h-.5*a*a*cost
        w=np.exp(x)
        tail=w[failed>0]
        top=np.sort(tail)[-10:].tolist()
        assert np.isfinite(w).all() and w.min()>0.
        details.append(dict(amount=a,delta=float((-np.expm1(x)*failed).sum()),
                            shift=float(np.expm1(x).sum()),second=float(w@w),
                            top=top,maximum=float(w.max()),wf=float(tail.sum())))
    return dict(n=len(length),failure=int(failed.sum()),steps=len(pred),direct=float(direct),
                cross=float(interaction),derivative=dot.tolist(),gain=gain.tolist(),
                used=float(cost.sum()),sat=int((cost>=.25-2.e-14).sum()),data=details)


@torch.no_grad()
def run(w,root,base,law,part,dev):
    assert part in POLICY
    data,stats,nets=approved(w,SEAL,dev)
    assert data['choice']['name']=='one44' and nets[2].width==44
    ix,stamp=batch_index(w,part)
    cdf=distributions(root,law,dev)
    log=[]
    for j,rec in enumerate(ix['records']):
        item=from_shard(base,part,rec,dev,cdf)
        x,p,pred,e=evaluate_card(item,stats,nets[:2])
        beta=predict(nets[2],x,p.float()).double()*data['choice']['factor']
        product=beta*basis(e,44)
        increments=torch.stack([cols.sum(1) for cols in product.split((8,8,28),dim=1)],1)
        args=[item['length'],item['fail'].double(),pred,beta[:,:8],increments,e]
        output=record(*(t.cpu().numpy() for t in args))
        output.update(i=rec['i'],rank=rec['rank'],raw=rec['raw'])
        log.append(output)
        if (j+1)%32==0:
            print('SHIFT',part,j+1,flush=True)
    assert len(log)==128 and sum(u['n'] for u in log)==128*WIDTH
    info=dict(part=part,choice=SEAL,operator=digest(Path(__file__)),plan=PLAN,design=DESIGN,
              actor=ACT,input=stamp,rows=log)
    f=w/f'sensitivityShift{part.capitalize()}88.json'
    print('SHIFT_DONE',part,receipt(f,info),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    assert len(sys.argv)==5
    dev=torch.device('cuda:0')
    setup(dev,887711)
    run(Path.cwd(),*(Path(x) for x in sys.argv[1:4]),sys.argv[4],dev)

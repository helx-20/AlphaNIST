"""Enumerate asymmetric lengths, affected prefixes and repeated source lanes."""
from types import SimpleNamespace
import torch

import stream_scores as s
from stream_order import FULL,FIRST,Event
from mirror_scores import MirrorScores,PAIRS,measure,durations


def centers():
    return (torch.tensor([.25,.9,-.05],dtype=torch.double),
            torch.tensor([.05,-.15,.21],dtype=torch.double)),torch.tensor([.3,1.1,.9],dtype=torch.double)


def cases():
    c,scale=centers()
    torch.manual_seed(183)
    times=torch.cartesian_prod(*(torch.tensor([1,7,8,9,31,32,33,141]) for _ in range(3)))
    y=torch.randn(len(times),3,4,3)
    w=torch.rand(len(y))*2.
    out,parts=measure(y,times,w,c,scale)
    for p,(i,j) in enumerate(PAIRS):
        d=y[:,i].double().sum(1)-y[:,j].double().sum(1)
        u=(times[:,i]-times[:,j])[:,None]
        z=(d-u*c[0])*(d-u*c[1])*w[:,None].double().square()/4.
        torch.testing.assert_close(out[:,p,0],z.sum(1))
        torch.testing.assert_close(out[:,p,1],(z*scale.square()).sum(1))
    torch.testing.assert_close(parts.sum(2),out)
    assert (durations(times)[:,:,0]==0).all()


def flow(empty=False):
    s.DIM=3
    base=torch.tensor([1.,-.5,2.])
    def mock(actor,st,path,coeff,*,full_backward=False):
        assert full_backward
        return coeff.sum(1)[:,None]*base
    s.wide_paths=mock
    centers_,scale=centers()
    m=MirrorScores(torch.arange(FULL),centers_,scale)
    m.full_backward=True
    term=torch.zeros(96,FULL,dtype=torch.bool)
    term[[1,7,45,79],0]=True
    term[[14,71],900]=True
    term[67,256]=True
    term[8,257]=True
    term[32,258]=True
    term[79,259]=True
    ages=torch.empty_like(term,dtype=torch.long)
    ages[0]=40
    for i in range(1,len(ages)):
        ages[i]=torch.where(term[i-1],0,ages[i-1]+1)
    adv=torch.ones_like(ages,dtype=torch.float32)
    for lane in range(256,260):
        adv[:,lane]=float(lane-254)
    ratio=torch.tensor([1.25])
    for t in range(0,96,32):
        if t<64 and not empty:
            i=8 if t==0 else 32
            dest=[256,257] if t==0 else [258,259]
            p=Event(FIRST+i,torch.tensor([900,900]),torch.tensor(dest),None,
                    torch.tensor([int(ages[i,900])]*2),2,1,[1]*3)
            m.admit(p,ratio.repeat(2))
        sl=slice(t,t+32)
        m.segment(FIRST+t,None,SimpleNamespace(dones=term[sl].unsqueeze(-1)),adv[sl],ages[sl],
                  torch.zeros_like(ages[sl]),ratio)
    ref,dt,v=m.result()
    assert len(ref['birth'])==3 and int(ref['steps'].sum())==78
    b=m.breakdown()['bands']
    if empty:
        assert not dt.numel() and not v.numel() and b.shape==(0,3,4,2)
        return
    assert dt.tolist()==[[7,60,1],[40,1,48]]
    y=torch.zeros(2,3,4,3)
    for k,(start,lanes) in enumerate(((8,[900,256,257]),(32,[900,258,259]))):
        for z,lane in enumerate(lanes):
            for tick in range(start//32*32,start+int(dt[k,z])):
                band=sum(tick>=start+offset for offset in (0,8,32))
                y[k,z,band]+=base*adv[tick,lane]
    value,parts=measure(y,dt,ratio.repeat(2),centers_,scale)
    torch.testing.assert_close(b,parts)
    torch.testing.assert_close(v,value)
    assert (b[1,:,0]==0).all() and (b[0,:,0]!=0).any()


if __name__=='__main__':
    torch.set_num_threads(2)
    cases()
    flow()
    flow(True)
    print('MIRROR_SCORES_OK')

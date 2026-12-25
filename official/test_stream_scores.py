"""Cross-check time conventions and the two gradient scales against full explicit paths."""
from types import SimpleNamespace
import torch
import stream_scores as s
from stream_run import ledger
from stream_order import Event,FULL,FIRST,STOP,END,REF
from stream_credit import replicate


def roll():
    torch.set_num_threads(2)
    rank=torch.arange(FULL)
    # Validate ledger against the actual order of requests, not a lane-sorted approximation.
    ticks=torch.arange(END)[:,None]
    age=(ticks%70).expand(-1,FULL).int().clone()
    done=age==69
    births=torch.where(torch.cat((torch.ones_like(done[:1]),done)).flatten())[0]
    births=births.view(-1,FULL).flip(1).flatten()
    u=torch.rand(len(births),generator=torch.Generator().manual_seed(240))
    cdf=torch.arange(1,5)/4.
    vals=torch.searchsorted(cdf,u,right=True)
    draw=SimpleNamespace(total=len(births),requests=[torch.stack((births,vals),1)],tape=[u],cdf=cdf)
    ids=vals.view(-1,FULL).flip(1)[(ticks//70).flatten()].int()
    rec=ledger(draw,rank,age,ids,done)
    assert torch.equal(rec['uniforms'],u)
    ids[31,18]+=1
    try:
        ledger(draw,rank,age,ids,done)
    except AssertionError:
        pass
    else:
        raise AssertionError('changed slot should be rejected')


def example():
    s.DIM=3
    centers=(torch.tensor([.1,.2,.3],dtype=torch.float64),torch.tensor([-.1,.1,.6],dtype=torch.float64))
    scale=torch.tensor([.25,.75,2.],dtype=torch.float64)
    basis=torch.tensor([1.,3.,-2.])
    # Every action has the same log-gradient vector; the advantage specifies its coefficient.
    def measure(actor,st,ids,c):
        return c.sum(1)[:,None]*basis
    s.wide_paths=measure
    score=s.Scores(torch.arange(FULL),centers,scale)
    ratio=torch.tensor([.25,1.25])
    term=torch.zeros(96,FULL,dtype=torch.bool)
    # Three births in lane 0. The third crosses the end of the counting window.
    term[[1,7,45,79],0]=True
    term[[11,31,63],1]=True
    term[55,900]=True
    term[[3,15,22,55],256]=True
    term[27,257]=True
    term[53,258]=True
    age=torch.empty_like(term,dtype=torch.long)
    age[0]=47
    for i in range(1,len(age)):
        age[i]=torch.where(term[i-1],0,age[i-1]+1)
    adv=torch.ones_like(age,dtype=torch.float32)
    adv[:,256]=2.
    adv[:,257]=3.
    adv[:,258]=4.
    for j in (0,32,64):
        t=j+FIRST
        d=term[j:j+32].clone()
        a=adv[j:j+32].clone()
        if j<64:
            for i,p in ([(8,256),(24,257)] if j==0 else [(32,258)]):
                e=Event(i+FIRST,torch.tensor([900]),torch.tensor([p]),None,torch.tensor([47+i]),0,0,[])
                score.admit(e,ratio[1:])
                d[:i-j,p]=False
                a[:i-j,p]=5.
        score.segment(t,None,SimpleNamespace(dones=d.unsqueeze(-1)),a,age[j:j+32],
                      torch.zeros_like(d,dtype=torch.long),ratio)
    ref,dt,val=score.result()
    assert sorted(zip(ref['birth'].tolist(),ref['steps'].tolist()))==[
        (354,6),(360,38),(364,20),(384,32),(398,34)]
    def direct(x,t,w):
        z=x*basis.double()
        m=(z-t*centers[0])*(z-t*centers[1])*w**2
        return torch.stack([m.sum(),(m*scale.square()).sum()])
    for tt,y in zip(ref['steps'],ref['values'],strict=True):
        torch.testing.assert_close(y,direct(tt,tt,.25))
    assert dt.tolist()==[[48,8],[32,4],[24,22]]
    for i,(x,t) in enumerate([(56-8*5-8*2,40),(56-24*5-4*3,28),(24-22*4,2)]):
        torch.testing.assert_close(val[i],direct(x,t,1.25)/4.)


if __name__=='__main__':
    roll()
    example()
    print('Multiple births, short and crossing paths, two centers, both metrics and exact reset order passed')

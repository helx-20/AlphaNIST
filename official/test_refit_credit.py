"""Small vectors with changed prefixes and a common clock. Check both metrics directly."""
from refit_credit import RefitScores,prefix_rows
from stream_order import FULL,FIRST,Event
from types import SimpleNamespace
import stream_scores as s
import torch


def test(mode=False,audit=True):
    s.DIM=3
    centers=(torch.tensor([.1,.2,.3],dtype=torch.float64),torch.tensor([-.1,.1,.6],dtype=torch.float64))
    scale=torch.tensor([.25,.75,2.],dtype=torch.float64)
    basis=torch.tensor([1.,3.,-2.])
    # Every action has the same log-gradient vector; the advantage specifies its coefficient.
    calls=[]
    def measure(actor,st,ids,c,*,full_backward=False):
        assert full_backward==mode
        calls.append((len(ids),int((c!=0).sum())))
        return c.sum(1)[:,None]*basis
    s.wide_paths=measure
    score=RefitScores(torch.arange(FULL),centers,scale)
    score.full_backward=mode
    probe=SimpleNamespace(full_backward=mode,accumulate=lambda *args:None)
    try:
        s.accumulate(None,None,torch.tensor([2]),torch.zeros(1,32),[0],{},probe,full_backward=not mode)
    except AssertionError as e:
        assert str(e)=='inconsistent reverse mode'
    else:
        raise RuntimeError('mixed precision path accepted')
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
                      torch.zeros_like(d,dtype=torch.long),ratio,probe if audit else None)
    assert calls[0]==(2,32) and len(calls)>=4  # 8 + 24 signed prefix terms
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


    parts=score.breakdown()['parts']
    for i,(post,k,t) in enumerate([(48-16,8,40),(32-12,24,28),(24-88,0,2)]):
        torch.testing.assert_close(parts[i,:,0],direct(post,t,1.25)/4.)
        torch.testing.assert_close(parts[i,:,1],direct(-4*k,0,1.25)/4.)
    # At local offset 24, an eight-step-old episode contributes only its last eight steps.
    q=torch.tensor
    who,lane,c=prefix_rows(FIRST,q([FIRST+24]*2),q([8,8]),q([0,1]),torch.stack([torch.ones(32),torch.zeros(32)],1))
    assert who.tolist()==[0] and lane.tolist()==[0] and c[0].nonzero().flatten().tolist()==list(range(16,24))
    z=RefitScores(torch.arange(FULL),centers,scale)
    assert z.breakdown()['parts'].shape==(0,2,2)


if __name__=='__main__':
    torch.set_num_threads(2)
    test()
    test(True)
    test(True,False)
    test(False,False)
    print('Exact suffix, prefix and signed cross terms, short ages, duplicate times and dormant rows OK')

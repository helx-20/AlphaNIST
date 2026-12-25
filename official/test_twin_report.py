"""End-to-end toy fork with two segments and unequal lifetimes, plus deliberately corrupt witnesses."""
from types import SimpleNamespace
import copy
import torch
import numpy as np
from stream_order import Event,FIRST,FULL
import stream_scores
from twin_credit import TwinScores
from twin_report import validate,bands
from twin_stats import values,infer,fit,solve


def sample():
    centers=torch.tensor([[.25,1.,2.],[.5,1.,-2.]],dtype=torch.double)
    scale=torch.tensor([.5,1.,3.],dtype=torch.double)
    # Negative log likelihood gradients are constant inside each lane here. The prefix was copied.
    axes=torch.zeros(64,FULL,3)
    axes[:,900,0]=1.
    axes[:24,256,0]=1.
    axes[24:,256,1]=1.
    raw=torch.ones((64,FULL))
    raw[:24,256]=5.
    raw[24:,256]=3.
    mu=torch.zeros(64,FULL,8)
    mu[26:31,256,0]=2.
    mu[39:41,256,0]=2.
    done=torch.zeros((64,FULL),dtype=torch.bool)
    done[55,900]=True
    done[40,256]=True
    age=torch.arange(40,104)[:,None].expand(-1,FULL)
    q=torch.tensor([1.25])
    def wide(actor,st,paths,c,*,full_backward=False):
        assert full_backward and (paths==paths[:,0,None]).all()
        return (axes[st.at:st.at+32,paths[:,0]]*c.T[...,None]).sum(0)
    old=(stream_scores.DIM,stream_scores.wide_paths)
    try:
        stream_scores.DIM,stream_scores.wide_paths=3,wide
        bank=TwinScores(torch.arange(FULL),centers,scale)
        bank.full_backward=True
        bank.admit(Event(FIRST+24,torch.tensor([900]),torch.tensor([256]),torch.tensor([[True]*4]),
                         torch.tensor([64]),0,1,[1]*4),q)
        for at in (0,32):
            u=slice(at,at+32)
            st=SimpleNamespace(at=at,dones=done[u].unsqueeze(-1),distribution_params=(mu[u],torch.ones_like(mu[u])))
            bank.segment(FIRST+at,None,st,raw[u],age[u],torch.zeros_like(done[u],dtype=torch.long),q)
        ref,steps,gain=bank.result()
        assert steps.tolist()==[[32,17]]
        result=bank.breakdown()
    finally:
        stream_scores.DIM,stream_scores.wide_paths=old
    panels=[dict(t=FIRST+24,offset=0,use=torch.tensor([[True]*4]))]
    z=dict(**result,panels=panels,gain=gain,steps=steps,reference=ref)
    rec=dict(union=1,counts=[1]*4,new=56)
    sums,g,v,m,proof,sd=validate(z,rec,False)
    assert not proof and sums[4]==56 and sums[5]==24.5 and m.tolist()==[1,9,7]
    assert [a['n'] for a in bands(v)]==[1,3,4,8,1]
    assert all(a['product']==3. and a['correlation'] is None for a in bands(v))
    # First prefix of 24, then 32 and 17 ticks for each side. Last eligible action is at relative tick 17.
    y=torch.tensor([56.+120.,17.*3.,0.],dtype=torch.double)
    delta=torch.tensor([56.-120.,-17.*3.,0.],dtype=torch.double)
    for j,h in enumerate([1.,scale]):
        base=[(y-49*c)*h*1.25/2 for c in centers]
        signs=[(delta-15*c)*h*1.25/2 for c in centers]
        torch.testing.assert_close(signs[0]@signs[1],gain[0,j])
        other=torch.tensor([3.,1.,0.],dtype=torch.double)*h*1.25/2
        l,r=(torch.stack([x,other,other*9,other*7]) for x in base)
        torch.testing.assert_close((l@r.T+r@l.T)/2,torch.from_numpy(g[j]))
    def bad(f):
        x=copy.deepcopy(z)
        f(x['twin'])
        try:
            validate(x,rec,False)
        except AssertionError:
            return
        raise AssertionError('invalid witness accepted')
    bad(lambda t:t['witness'][0]['group'].fill_(0))
    bad(lambda t:t['witness'][1]['tick'].add_(1))
    bad(lambda t:t['witness'][0]['sd'].fill_(0.))
    bad(lambda t:t['witness'][1]['raw'].fill_(float('inf')))
    bad(lambda t:t['witness'].pop())
    bad(lambda t:t['gram'][0,0,0,1].add_(1))
    bad(lambda t:t['ids'].add_(1))


def statistical():
    a=np.array([[2.,1.,0.],[1.,2.,.1],[0.,.1,1.]])
    z,_=solve(a,[10.,1.06,-9.])
    np.testing.assert_allclose(z,[1.,.08,-1.],rtol=1.e-6)
    rng=np.random.default_rng(888)
    m=rng.uniform(30.,400.,(288,17))
    m[:,1]*=80
    m[:,2:4]*=1000
    m[:,5]*=5
    m[:,6:8]*=70
    w=rng.normal(size=(288,2,4,10))
    w[:,:,0]+=w[:,:,1:4].sum(2)*.3
    gram=w@w.swapaxes(-1,-2)
    stat=infer(m,gram,400)
    gm=np.concatenate([m[:,:8],gram.reshape(288,-1)],1)
    co,_=fit(gm[:96])
    mod=gm.copy()
    mod[96:]*=45.
    np.testing.assert_array_equal(fit(mod[:96])[0],co)
    assert np.array_equal(co,np.array(stat['fit']['beta']))
    x=gm[96:].sum(0)
    vals,_=values(x[None],co)
    for k,key in enumerate(('raw','adam')):
        c,v=x[1]/x[0],x[k+2]/x[0]
        d,g=x[5]/x[4],x[6+k]/x[4]
        p=x[8:].reshape(2,4,4)[k]/x[4]
        for j,name in enumerate(('plain','first','joint')):
            h=np.r_[1.,-co[j]]
            direct=(c+d)*(v-g+h@p@h-p[0,0])/(c*v)-1.
            np.testing.assert_allclose(vals[0,k,j],direct,rtol=1.e-10,atol=1.e-15)
            np.testing.assert_allclose(stat['scales'][key]['details'][name]['value'],direct)
    gram[:96,:,0,1]=gram[:96,:,1,0]=0.
    st=infer(m,gram,300)
    assert st['scales']['raw']['details']['first_minus_plain']['joint']==[0.,0.]


if __name__=='__main__':
    torch.set_num_threads(2)
    sample()
    statistical()
    print('TWIN_OK: cross-period reciprocal gradients, common terminal clocks, 7 corruptions and joint fitting')

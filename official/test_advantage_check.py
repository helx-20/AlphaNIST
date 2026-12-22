"""Check exact storage capture, analytic reductions, block boundaries and tampering."""
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from advantage_check import check,compare,load,summarize
from advantage_trace import Trace
from risk_draw import RiskDraw
from search_trial import Trial


def failure(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('bad ledger accepted')


def main():
    torch.manual_seed(449)
    raw=torch.tensor([-.5,1.,2.,6.],dtype=torch.float32)
    orig=(raw-raw.mean())/(raw.std()+1.e-8)
    w=torch.tensor([2.,1.,.25,.5])
    data=torch.stack((raw,orig,w)).reshape(1,3,2,2)
    z,weight=compare(data)
    a=raw.numpy().astype(float)
    p=(w.double()/w.double().mean()).float().double().numpy()
    m=np.average(a,weights=p)
    sd=np.sqrt(np.average((a-m)**2,weights=p)*4/3)
    before=(a-a.mean())/(a.std(ddof=1)+1.e-8)
    after=(a-m)/(sd+1.e-8)
    mask=before*after<0
    assert mask.any() and abs(m-float(z['weighted_mean'][0]))<1.e-12
    assert abs(sd-float(z['weighted_sd'][0]))<1.e-12
    assert abs(z['cross'][0]-mask.mean())<1.e-12
    assert abs(z['cross_weight'][0]-np.average(mask,weights=p))<1.e-12
    assert abs(z['weighted_mse'][0]-np.average((before-after)**2,weights=p))<1.e-12
    data[:,2]=1.
    q,_=compare(data)
    assert all(q[k][0]==0 for k in ('cross','weighted_mse','shift','zero'))
    data[:,:2]=0.
    q,_=compare(data)
    assert q['zero'][0]==1 and q['cross'][0]==0 and summarize(q)['abs_fraction_cross'] is None
    data[:,2]=0.
    failure(lambda:compare(data))

    with tempfile.TemporaryDirectory() as folder:
        tr=Trial('score',966,36)
        st=SimpleNamespace(num_transitions_per_env=32,num_envs=11,device='cpu',step=32)
        draw=RiskDraw(st,4,loss=True)
        draw.cursor=32
        trace=Trace(folder,tr,966,st)
        for j in range(tr.updates):
            st.values=torch.randn(32,11,1)
            st.returns=st.values+torch.randn_like(st.values)
            a=st.returns-st.values
            st.advantages=(a-a.mean())/(a.std()+1.e-8)
            draw.weights.uniform_(.04,1.99)
            original=[t.clone() for t in (st.values,st.returns,st.advantages,draw.weights)]
            before=torch.get_rng_state()
            trace.read(32*(j+1),st,draw)
            assert torch.equal(before,torch.get_rng_state())
            assert all(torch.equal(u,v) for u,v in zip(original,(st.values,st.returns,st.advantages,draw.weights)))
            assert torch.equal(a[...,0],trace.data[j,0])
            assert torch.equal(st.advantages[...,0],trace.data[j,1])
            assert torch.equal(draw.weights,trace.data[j,2])
            draw.weights.zero_()
        trace.save(32*tr.updates)
        rows=load(Path(folder)/'advantages-966.pt')['data']
        assert torch.equal(rows,trace.data)
        ids=torch.arange(0,tr.updates*352,39)
        coverage=torch.zeros((len(ids),7),dtype=torch.float64)
        coverage[:,0]=ids
        w=rows[:,2].flatten(1).double()
        coverage[:,4]=w.flatten()[ids]
        coverage[:,5]=(w/w.mean(1,keepdim=True)).flatten()[ids]
        u=check(rows,coverage)
        assert summarize(u)['worker_updates']==36
        q=check(rows,coverage,block=7)
        for k in u: np.testing.assert_allclose(u[k],q[k],atol=1.e-12)
        rows[8,1,4,5]+=1.
        failure(lambda:check(rows,coverage))
        rows[8,1,4,5]-=1.
        for k in (0,4,5):
            cp=coverage.clone()
            cp[20,k]+=1.
            failure(lambda:check(rows,cp))
    print('ADVANTAGE_CHECK_OK')


if __name__=='__main__':
    main()

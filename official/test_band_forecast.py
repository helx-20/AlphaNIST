"""Direct per-episode loss, proposal equivalence and same-slot prior checks."""
import numpy as np
from band_forecast import GRID
import torch
from band_forecast import METHODS,evaluate,forecast,group,summary,loss
from online_starts import propose
from risk_bands import FIRST_BANDS as BANDS,groups


def test():
    rng=np.random.default_rng(2035)
    n=1033
    cell=rng.integers(0,35,n)
    cells=torch.from_numpy(cell)
    h=np.zeros((n,3))
    h[:,1]=rng.integers(0,30,n)
    h[:,0]=h[:,1]*rng.integers(1,351,n)
    h[:,2]=rng.binomial(h[:,1].astype(int),rng.random(n)**5)
    h*=.92
    x=torch.tensor(rng.normal(size=(n,3))).softmax(1)
    b={k:groups(cells,x,m).numpy() for k,m in [('safety','band'),('any','bandtotal')]}
    p=.2/np.bincount(cell%5)[cell%5]
    rates={}
    proposals={}
    for m in METHODS:
        f,q=forecast(cell,h,b,m)
        info={'groups':torch.from_numpy(b[BANDS[m][1]])} if m in BANDS else None
        if m in ('history','cell',*BANDS):
            torch_q=propose(cells,torch.from_numpy(h),m,info)
            np.testing.assert_allclose(q,torch_q.numpy(),rtol=1e-12,atol=1e-15)
        rates[m]=f
        proposals[m]=q
    j=np.argmax(h[:,1])
    mask=cell%5==cell[j]%5
    base=(h[mask,2].sum()+1)/(h[mask,1].sum()+100)
    assert np.isclose(rates['history'][j],(h[j,2]+32*base)/(h[j,1]+32))
    assert len(set(GRID.values()))==12
    for m,(label,k) in GRID.items():
        if m in BANDS:
            assert (k,label)==BANDS[m]
        avg=base
        if label!='task':
            idx=cell if label=='type' else b[label]
            inside=mask&(idx==idx[j])
            avg=(h[inside,2].sum()+32*base)/(h[inside,1].sum()+32)
        assert np.isclose(rates[m][j],(h[j,2]+k*avg)/(h[j,1]+k))
    # Evaluate one fixed exposure, with a mixture of both kinds of failure.
    q0=proposals['band']
    s=rng.choice(n,size=5000,p=q0)
    length=rng.integers(1,351,len(s))
    result=rng.integers(1,4,len(s))
    obs=group(s,length,result,n)
    w=p[s]/q0[s]
    bad=result>=2
    sums=[]
    for m in METHODS:
        r=rates[m][s]
        row=evaluate(p,q0,obs,rates[m],proposals[m])
        nll=np.where(bad,-np.log(r),-np.log1p(-r))
        np.testing.assert_allclose(row[:4],[w.sum(),w@bad,w@nll,w@(r-bad)**2])
        if m=='band':
            np.testing.assert_allclose(row[4:],[len(s),bad.sum(),w@bad,(w*w)@bad])
        sums.append(row)
    clean=h[:,2]==0
    partial=np.array([loss(p[clean],q0[clean],obs[clean],rates[m][clean]) for m in METHODS])
    rows=summary(partial)
    eligible=clean[s]
    assert np.isclose(rows['band']['brier'],
                      np.average((rates['band'][s[eligible]]-bad[eligible])**2,weights=w[eligible]))
    assert rows['band']['projected'] is None
    stats=summary(np.array(sums)*2)
    assert stats['band']['projected']['failures']==2*bad.sum()
    assert np.isclose(stats['band']['failure_rate'],w@bad/w.sum())
    assert np.isclose(stats['history']['brier'],np.average((rates['history'][s]-bad)**2,weights=w))
    print('BAND_FORECAST_OK')


if __name__=='__main__':
    torch.set_num_threads(1)
    test()

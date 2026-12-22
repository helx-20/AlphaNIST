"""Direct per-action calculation, clock tests and an equal-cost two-episode example."""
import numpy as np
import torch

from slot_advantage import ready,replay,episode_sums,second,compare,scores
from target_reset import probabilities
from slot_advantage_report import overlap,pooled
from test_online_starts import test as simulate,reject


def direct(data,rows):
    end,idx,_,length,_,_,_=rows.T
    raw,z,w=data.double().unbind(1)
    v=(w/w.mean((1,2),keepdim=True)).float().double()
    y=torch.stack((raw,z,raw*v,z*v),2).square().flatten(0,1).numpy()
    return np.array([y[e-l:e,:,j].sum(0) for e,l,j in zip(end,length,idx,strict=True)])


def clock():
    # A start at 1,599 ends at 1,949. Its last advantages need the rollout
    # ending at 1,952. That tick's reset precedes the return calculation.
    times=[0,300,600,900,1200,1500,1599,1949,1984]
    cells=torch.arange(10)
    rows=np.array([[e,0,k,e-l,1,np.float32(1.).view(np.int32),k]
                   for k,(l,e) in enumerate(zip(times[:-1],times[1:],strict=True))],dtype=np.int32)
    data=torch.ones((62,3,32,1))
    def make():
        return replay(cells,rows,episode_sums(data,rows)[:,0],1984)
    cut,q,_,_=make()
    data[60,0]*=20
    c2,q2,_,_=make()
    assert cut.tolist()==[0,1953] and np.array_equal(cut,c2)
    assert q[1,6]<q2[1,6]
    first=np.arange(1953)
    np.testing.assert_array_equal(q[cut.searchsorted(first,side='right')-1],
                                  q2[c2.searchsorted(first,side='right')-1])


def transitions():
    # Both law changes receive traffic. The episode with start 1,952 still
    # comes from the old RMS law even though the failure score changed at 1,950.
    p=np.array([.5,.5])
    q=np.array([.6,.4])
    r=np.array([.75,.25])
    starts=np.arange(1949,1955)
    w=np.where(starts>=1950,.5/.6,1.).astype(np.float32)
    rows=np.zeros((len(starts),7),np.int32)
    rows[:,0]=starts+1
    rows[:,3:5]=1
    rows[:,5]=w.view(np.int32)
    records=np.ones((len(rows),4))
    m,_,parts=compare(rows,records,([0,1950],np.stack((p,q))),
                      ([0,1953],np.stack((p,r))),2304)
    assert [z['episodes'] for z in parts]==[1,3,2]
    np.testing.assert_allclose(m[:,0],[6.,1.+5*(.5/.6)**2,4.+2*(.5/.75)**2])
    np.testing.assert_allclose(m[:,2],6.)


def initial_law():
    # Worker 967 exposed a last-bit mismatch when uniformity was reconstructed
    # as a mixture of equal scores and the actual target probabilities.
    sizes=torch.tensor([1618,1569,1663,1679,1663])
    cells=torch.arange(5).repeat_interleave(sizes)
    p=probabilities(cells)[0].numpy()
    h=np.zeros((len(cells),4))
    np.testing.assert_array_equal(scores(cells,h)[0],p)
    h[0]=[20,1,0,17]
    h[-1]=[50,1,1,0]
    q=scores(cells,h)[0]
    blank=cells.numpy()!=0
    np.testing.assert_array_equal(q[blank],p[blank])
    assert q[0]!=p[0]


def test():
    initial_law()
    clock()
    transitions()
    assert ready(1)==1953 and ready(2)==3553
    # Raw duration 5+10. Alternative duration 2*5 + .5*10. Mean step weight 20/15.
    duration=np.array([5.,10.])
    y=np.array([[10.,2.],[8.,3.]])
    ratio=np.array([2.,.5])
    w=np.array([1.,2.])
    check=second(duration,y,ratio,w)
    np.testing.assert_allclose(check,[36/15,10/15,36/15*(15/20)**2,10/15*(15/20)**2])
    a,_=simulate()
    cells=a['slots']['cells']
    x=a['draw_summary']
    rows=x['rows'].numpy()
    n=len(a['first'])
    t=a['ticks']
    end,idx,slot,length,_,bits,_=rows.T
    rng=np.random.default_rng(671)
    raw=rng.normal(size=(t,n)).astype(np.float32)
    weight=np.zeros_like(raw)
    for e,j,k,l,b in zip(end,idx,slot,length,bits,strict=True):
        raw[e-l:e,j]*=k+1
        weight[e-l:e,j]=b.view(np.float32)
    z=raw.reshape(-1,32,n)
    normalized=(z-z.mean((1,2),keepdims=True))/z.std((1,2),ddof=1,keepdims=True)
    data=torch.from_numpy(np.stack((z,normalized,weight.reshape(z.shape)),1))
    expected=direct(data,rows)
    v=episode_sums(data,rows,13)
    np.testing.assert_allclose(v,expected,atol=1.e-9,rtol=1.e-12)
    np.testing.assert_array_equal(episode_sums(data,rows,64),v)
    corrupt=data.clone()
    corrupt[0,2,0,0]*=.99
    reject(lambda:episode_sums(corrupt,rows))
    cut,q,rms,f=replay(cells,rows,v[:,0],t)
    assert cut.tolist()==[0,1953,3553]
    other=v[:,0].copy()
    other[end-length>=1600]*=.01
    np.testing.assert_array_equal(replay(cells,rows,other,t)[1][:2],q[:2])
    actual=np.array(x['boundaries']),x['laws'].numpy()
    m,w,layers=compare(rows,v,actual,(cut,q),t)
    high=overlap(cells,rows,cut,rms,f,t-350)
    out=pooled([(m,w,layers,high)])
    valid=end-length<=t-350
    np.testing.assert_allclose(w,expected[valid,2:].sum(0))
    assert out['actions']==length[valid].sum()
    assert out['uniform']['scaled_raw']['relative']==1.
    # If both candidates use the same law they give identical moments, even across refreshes.
    same=compare(rows,v,actual,actual,t)[0]
    np.testing.assert_array_equal(same[1],same[2])
    assert any(r['first']==1953 for r in layers)
    print('SLOT_ADVANTAGE_OK',out['actions'],len(layers))


if __name__=='__main__':
    torch.set_num_threads(2)
    test()

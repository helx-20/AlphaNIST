"""Independently index the first terminal action, then price paired binary outcomes."""
import numpy as np
from stream_order import FIRST,END,FULL,CLOCK


class EndIndex:
    def __init__(self,end,bits,resets):
        assert end.ndim==bits.ndim==1 and end.shape==bits.shape
        assert end.dtype==np.int32 and bits.dtype==np.int8
        assert (np.diff(end)>0).all() and (end>=FIRST*FULL).all() and (end<END*FULL).all()
        assert ((bits>=0)&(bits<=3)).all()
        # A reset at tick t+1 follows the last action t, even for the archival reset at END.
        mark=resets[:,0].astype(np.int64)-FULL
        np.testing.assert_array_equal(np.sort(mark[mark>=FIRST*FULL]),end)
        tick,lane=np.divmod(end.astype(np.int64),FULL)
        key=lane*END+tick
        order=np.argsort(key)
        self.key=key[order]
        self.code=np.array([2,0,1,1],np.int64)[bits[order]]
        self.overlap=int((bits==3).sum())

    def at(self,tick,lanes,steps):
        assert lanes.shape==tick.shape==steps.shape
        assert ((tick>=FIRST)&(tick<END)&(lanes>=0)&(lanes<FULL)).all()
        assert ((steps>0)&(steps<=350)&(tick+steps<=END)).all()
        key=lanes.astype(np.int64)*END+tick
        pos=np.searchsorted(self.key,key)
        assert (pos<len(self.key)).all()
        # A second terminal one tick later must never validate an overlong first episode.
        np.testing.assert_array_equal(self.key[pos],key+steps-1)
        return self.code[pos]


def population(idx,j):
    """Sensitivity only. Original candidate lanes retain their ordinary action marginal."""
    take=j.on_pool&j.window
    step=j.clocks(take)
    reason=idx.at(j.start[take],j.lane[take],step)
    w=j.weight[j.slot[take]].astype(float)
    assert ((reason!=2)|(step==350)).all() and (w>0).all()
    return np.stack([np.array([ok.sum(),step[ok].sum(),w[ok].sum(),w[ok]@w[ok]])
                     for ok in [reason==k for k in range(3)]])


def incidence(out):
    """Gain in affected roots vs a random single path from the same pair."""
    assert out.ndim==2 and out.shape[1]==3 and np.isin(out,(0,1,2)).all()
    fail=out!=0
    extra=[]
    for i,j in [(0,1),(0,2),(1,2)]:
        a,b=fail[:,i],fail[:,j]
        change=(a|b).sum()-(a.sum()+b.sum())/2
        assert change==(a!=b).sum()/2
        extra.append(change)
    return np.array([extra[0],(extra[1]+extra[2])/2])


def identify(f,j,q):
    a=f['failure']
    idx=EndIndex(a['end'].numpy(),a['bits'].numpy(),f['resets'].numpy())
    ref=f['reference']
    t,l,s=[ref[k].numpy().astype(np.int64) for k in ('birth','lane','steps')]
    ids=t*FULL+l
    np.testing.assert_array_equal(a['ids'],ids)
    np.testing.assert_array_equal(np.sort(ids),np.sort((j.start*FULL+j.lane)[j.on_ref&j.window]))
    code=idx.at(t,l,s)
    np.testing.assert_array_equal(code,a['code'])
    assert ((code!=2)|(s==350)).all()
    for t,z in zip(CLOCK,[v for v in f['panels'] if v['t']>=FIRST],strict=True):
        risk=z['risk81'].numpy()
        v=z['value81'].numpy()
        assert t==z['t'] and v.shape==(FULL,) and risk.shape==(FULL,3)
        assert np.isfinite(v).all() and np.isfinite(risk).all() and ((risk>=0)&(risk<=1)).all()
        np.testing.assert_allclose(risk[:,:2].sum(1),risk[:,2],atol=2.e-7,rtol=0.)
        if 'value' in z:
            np.testing.assert_array_equal(v,z['value'])
    times=np.concatenate([np.full(len(z['src'])//2,z['t'],np.int64)
                          for z in f['panels'] if z['t']>=FIRST])
    lanes=f['coupling']['lanes'].numpy().astype(np.int64)
    assert lanes.shape==q['steps'].shape==(len(times),3)
    out=idx.at(np.broadcast_to(times[:,None],lanes.shape),lanes,q['steps'])
    np.testing.assert_array_equal(out,q['outcome'])
    # Always recover the weight from A's birth. B and C occupy borrowed lanes.
    pos=np.searchsorted(j.key,lanes[:,0]*(END+1)+times,side='right')-1
    np.testing.assert_array_equal(lanes[:,0],j.lane[pos])
    np.testing.assert_array_equal(j.task[j.slot[pos]],q['task'])
    assert (j.start[pos]<=times).all() and (j.end[pos]==times+q['steps'][:,0]).all()
    w=j.weight[j.slot[pos]].astype(np.float64)
    assert (w>0).all() and np.isfinite(w).all()
    return code,w,idx.overlap,population(idx,j)


def binary(out,steps,w):
    """Totals over one card. Divide the cost and gain by pool births, never by forks."""
    assert steps.shape==out.shape==(len(w),3) and np.isin(out,(0,1,2)).all()
    assert np.isfinite(w).all() and (w>0).all() and (steps>0).all()
    fail=out!=0
    ww=w.astype(np.float64)**2
    terms=[]
    only=[]
    for i,j,k in [(0,1,2),(1,0,2),(2,0,1)]:
        unique=(fail[:,i]!=fail[:,j])&(fail[:,i]!=fail[:,k])
        only.append(ww[unique].sum())
    for i,j in [(0,1),(0,2),(1,2)]:
        gain=ww[fail[:,i]!=fail[:,j]].sum()/4
        cost=(steps[:,i].sum()+steps[:,j].sum())/2
        terms.append([cost,gain])
        x,y=fail[:,i].astype(float),fail[:,j].astype(float)
        np.testing.assert_allclose(gain,ww@((x+y)/2-((x+y)/2)**2),rtol=1.e-12,atol=1.e-11)
        np.testing.assert_allclose(gain,(only[i]+only[j])/4,rtol=1.e-12,atol=1.e-11)
    anti,ac,bc=np.asarray(terms)
    iid=(ac+bc)/2
    np.testing.assert_allclose(anti[1]-iid[1],(only[0]+only[1]-2*only[2])/8,
                               atol=1.e-11,rtol=1.e-12)
    return np.r_[anti,iid,only]

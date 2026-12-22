"""Independent reset and weight replay for adaptive starts plus per-step copies."""
import numpy as np
from blend_starts import BLENDS


def check(cells,method,data,d,n,ticks,initial,slot):
    """Match every ticket, including dropped resets and unused final assignments."""
    divisor,mix=BLENDS[method]
    k=len(cells)
    task=cells.astype(np.int64)%5
    weight=.2/np.bincount(task,minlength=5)[task]
    z=data['draw_summary']
    assert z['proposal']==method and z['mix']==mix and z['half']==9600
    changes=np.array([0,*range(1950,ticks+2,1600)])
    assert z['boundaries']==changes.tolist()
    raw=z['laws'].numpy()
    cdf=z['cdf'].numpy()
    assert raw.shape==cdf.shape==(len(changes),k)
    np.testing.assert_allclose(weight,data['p'].numpy(),rtol=1.e-12,atol=0.)
    weight=data['p'].numpy()
    assert np.array_equal(raw[0],weight) and np.array_equal(raw[-1],data['q'].numpy())
    assert (raw>=(1-mix)*weight[None,:]).all()
    issue=z['issues'].numpy()
    uniforms=z['uniforms'].numpy()
    assert issue.shape==uniforms.shape==(z['total'],)
    assert ((0<=uniforms)&(uniforms<1)).all() and (np.diff(issue//n)>=0).all()
    end,roots,slots,paths,done,bad,_=d['ends'].numpy().T
    gone,unused,_=d['discarded'].numpy().T
    fresh=end[-n:][done[-n:]==1]+n
    jobs=np.concatenate((initial,gone,fresh))
    assigns=np.concatenate((slot,unused,d['tail'].numpy()))
    perm=jobs.argsort()
    ordered=jobs[perm]
    assert (np.diff(ordered)>0).all() and np.array_equal(ordered,np.sort(issue))
    targets=assigns[perm][np.searchsorted(ordered,issue)]
    offsets=[*np.searchsorted(issue//n,changes).tolist(),len(issue)]
    assert offsets==z['limits']
    start=roots//n
    length=end//n+1-start
    order=task.argsort(kind='stable')
    hist=np.zeros((3,k),np.float64)
    group=(start//1600).argsort(kind='stable')
    boundary=np.searchsorted(start[group],np.arange(len(changes))*1600)
    stats=[]
    for j,first in enumerate(changes):
        retained=0
        if j:
            ix=group[boundary[j-1]:boundary[j]]
            assert (done[ix]==1).all() and (end[ix]//n+1<first).all()
            inv=1./paths[ix]
            hist*=2.**(-50./300.)
            for i,x in enumerate([length[ix]*inv,inv,bad[ix]*inv]):
                added=np.bincount(slots[ix],x,minlength=k)
                if i==1:
                    retained=int(np.count_nonzero((initial//n>=(j-1)*1600)&(initial//n<j*1600)))
                    np.testing.assert_allclose(added,added.round(),atol=1.e-9,rtol=0)
                    assert int(added.round().sum())==retained
                    added=added.round()
                hist[i]+=added
            q=weight*(1-mix)
            for t in range(5):
                which=task==t
                cost,count,errors=hist[:,which]
                duration=(cost.sum()+640)/(count.sum()+10)
                p=(errors.sum()+1)/(count.sum()+100)
                rate=(errors+32*p)/(count+32)
                size=(cost+32*duration)/(count+32)
                odds=np.sqrt(rate/size)
                q[which]+=.2*mix*odds/odds.sum()
            np.testing.assert_allclose(raw[j],q,rtol=2.e-11,atol=1.e-16)
        lo,hi=offsets[j:j+2]
        assert cdf[j,-1]==1. and (np.diff(cdf[j])>0).all()
        np.testing.assert_allclose(cdf[j],raw[j,order].cumsum(),atol=2.e-12,rtol=0)
        expected=order[cdf[j].searchsorted(uniforms[lo:hi],side='right')]
        assert np.array_equal(expected,targets[lo:hi])
        ratio=weight/raw[j]
        stats.append(dict(first=int(first),issued=hi-lo,retained=retained,
                          min_ratio=float(ratio.min()),max_ratio=float(ratio.max())))
    return stats,(weight/raw).astype(np.float32),changes


def issue_weight(clock,first,slot):
    _,laws,changes=clock
    return laws[changes.searchsorted(first,side='right')-1,slot]


def verify_steps(data,d,trace,n,method,block=64):
    """Compare all raw PPO weights, lane by lane, against issue and fork history."""
    from score_report import audit_starts,segments
    ticks=d['ticks']
    assert method in BLENDS and d['method']==method and trace.shape==(ticks//32,3,32,n)
    cells=data['slots']['cells'].numpy()
    cap=d['capacity'].numpy()
    ends=d['ends'].numpy()
    discard=d['discarded'].numpy()
    events=d['rows'][:,:-1].numpy().astype(np.int32)
    ids,slots,_=audit_starts(data,cap,cells,ends,discard,n,ticks,d['tail'].numpy())
    time=check(cells,method,data,d,n,ticks,ids,slots)
    start,stop,root,slot,path=segments(ids,slots,events,discard,ends,n,ticks)
    first=root//n
    task=cells[slot]%5
    resets=cap[first,task,0]
    keep=resets-cap[first,task,2]
    assert (keep>0).all()
    origin=issue_weight(time,first,slot)
    w=(resets/keep).astype(np.float32)/path.astype(np.float32)*origin
    edges=np.r_[np.where(start==0)[0],len(start)]
    assert len(edges)==n+1
    for j in range(0,n,block):
        last=min(j+block,n)
        sel=slice(edges[j],edges[last])
        ex=np.repeat(w[sel],stop[sel]-start[sel])
        observed=trace[:,2,:,j:last].numpy().transpose(2,0,1).reshape(-1)
        assert np.array_equal(observed,ex)
    return dict(verified=n*ticks,minimum=float(w.min()),maximum=float(w.max()))

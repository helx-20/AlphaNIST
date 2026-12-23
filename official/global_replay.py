"""Independent, chronological CPU reconstruction of the mixed reset and fork proposals."""
import numpy as np

from pool_catalog import SIZE,WIDTH
from risk_coverage import FIELDS
from tree_slots import SLOT_FIELDS


def table(tasks,risk,d,series=None):
    assert tasks.shape==risk.shape==(SIZE,) and risk.dtype==np.float64
    assert (tasks>=0).all() and (tasks<5).all()
    n=np.bincount(tasks,minlength=5)
    assert n.min()>0 and np.isfinite(risk).all() and risk.min()>=0 and risk.max()<=1
    p=.2/n[tasks]
    q=.5/SIZE+.5*risk/risk.sum()
    np.testing.assert_allclose(d['p'].numpy(),p,rtol=1.e-14,atol=0)
    np.testing.assert_allclose(d['q'].numpy(),q,rtol=1.e-14,atol=0)
    q=d['q'].numpy()
    weights=(p/q).astype(np.float32)
    assert weights.max()*4/3<2.8
    summary=d['draw_summary']
    assert summary['seed']==d['seed']+760000
    num=summary['total']
    assert summary['tick']==d['ticks'] and num>=WIDTH
    resets=summary['resets'].numpy()
    u=summary['uniforms'].numpy()
    assert resets.shape==(num,2) and u.shape==(num,) and u.dtype==np.float64
    assert (u>=0).all() and (u<1).all()
    cdf=q.cumsum()
    assert abs(cdf[-1]-1.)<1.e-10
    cdf[-1]=1.
    at,slot=resets.astype(np.int64).T
    if series is None:
        assert 'versions' not in summary
        assert np.array_equal(slot,np.searchsorted(cdf,u,side='right'))
    else:
        from flow_proof import changes
        weights=changes(tasks,p,q,at,slot,u,summary,series)
    assert len(np.unique(at))==num and at.min()==0 and at.max()<(d['ticks']+1)*WIDTH
    # Keep actual order within each batch for the CDF reconstruction.
    cut=np.searchsorted(at//WIDTH,np.arange(d['ticks']+2))
    assert (np.diff(at//WIDTH)>=0).all() and cut[1]==WIDTH
    assert np.array_equal(d['first'].numpy()[at[:WIDTH]],slot[:WIDTH])
    bins=np.bincount(slot,minlength=SIZE)
    assert np.array_equal(bins,d['draws'].numpy())
    def totals(v):
        return np.bincount(tasks,weights=v,minlength=5)
    np.testing.assert_allclose(totals(p),.2,rtol=0,atol=2.e-12)
    for key,x in [('p',p),('q',q),('draws',bins),
                  ('slots',np.ones(SIZE)),('unique',bins>0)]:
        np.testing.assert_allclose(summary[key],totals(x),rtol=1.e-10,atol=1.e-12)
    if series is None:
        np.testing.assert_allclose(summary['weighted_draws'],totals(bins*(p/q)),rtol=1.e-10,atol=1.e-12)
    return at,slot,cut,weights


def reconstruct(score,age,units,draw,quota=50):
    """No task argument. Rank ties by lane and rotate each low quartet by the recorded draw."""
    eligible=np.flatnonzero((age>0)&((units==12)|(units==6)))
    n=len(eligible)
    order=eligible[np.argsort(-score[eligible],kind='stable')]
    assert quota in (50,100,200)
    low=order[n//quota:][::-1]
    pool=low[units[low]==12]
    capacity=len(pool)//4
    src=order[:min(capacity,n//quota)]
    preferred=(np.arange(len(src))<n//(4*quota))&(units[src]==12)
    fan=np.where(preferred&(preferred.cumsum()<=(capacity-len(src))//2),4,2)
    sources=np.repeat(src,fan-1)
    assert draw.shape==sources.shape and ((0<=draw)&(draw<4)).all()
    groups=pool[:4*len(sources)].reshape(-1,4)
    ix=(draw[:,None]+np.arange(4))%4
    rotated=np.take_along_axis(groups,ix,axis=1)
    return eligible,src,fan,sources,rotated

class Transfers:
    def __init__(self,tape,forks,ticks,quota=50):
        self.quota=quota
        self.score=tape['scores'].numpy()
        self.moves=tape['moves'].numpy().astype(np.int64)
        assert self.score.shape==((ticks-1)//8,WIDTH) and self.moves.shape[1]==7
        assert np.isfinite(self.score).all() and self.score.min()>=0 and self.score.max()<=1
        assert tape['fields']==['tick','source','dest','keep1','keep2','keep3','draw']
        self.end=np.searchsorted(self.moves[:,0],np.arange(ticks+1))
        assert self.end[-1]==len(self.moves) and (np.diff(self.moves[:,0])>=0).all()
        assert ((self.moves[:,0]>0)&(self.moves[:,0]%8==0)).all()
        self.rows=forks['rows'].numpy()
        self.sizes=forks['per_check'].numpy()
        self.summary=forks['counts'].numpy()
        assert self.sizes.shape==(len(self.score),5) and self.rows.shape[1]==8
        assert (forks['period'],forks['quota'])==(8,quota)
        assert np.array_equal(forks['dropped'].numpy(),np.bincount(self.moves[:,6],minlength=4))
        self.counts=np.zeros((5,6),dtype=np.int64)
        self.low=forks['temporal']['low'].numpy()[:,:,2]
        self.cross=np.zeros((5,5),dtype=np.int64)
        self.deviation=0.
        self.variance=0.
        self.cursor=0

    def apply(self,t,age,units,slot,root,tasks,weight):
        j=t//8-1
        scores=self.score[j]
        start,end=self.end[t:t+2]
        events=self.moves[start:end]
        eligible,src,fan,s,group=reconstruct(scores,age,units,events[:,6],self.quota)
        assert np.array_equal(events[:,1],s) and np.array_equal(events[:,2:6],group)
        assert np.array_equal(self.low[start:end],scores[group].astype(np.float32))
        task=tasks[slot]
        by_step=np.bincount(task[eligible],minlength=5)
        assert np.array_equal(by_step,self.sizes[j])
        self.counts[:,0]+=by_step
        self.counts[:,1]+=np.bincount(task[src],minlength=5)
        self.counts[:,2]+=np.bincount(task[src[fan==4]],minlength=5)
        self.counts[:,3]+=np.bincount(task[src[units[src]==6]],minlength=5)
        copies=np.bincount(task[s],minlength=5)
        self.counts[:,4]+=copies
        if t%32:
            self.counts[:,5]+=copies
        new=np.column_stack((np.full_like(src,t),task[src],age[src],slot[src],fan,units[src],
                             scores[src],fan-1)).astype(np.float32)
        assert np.array_equal(self.rows[self.cursor:self.cursor+len(src)],new)
        self.cursor+=len(src)
        dst=group[:,0]
        self.cross+=np.bincount(5*task[s]+task[dst],minlength=25).reshape(5,5)
        # Conditional change in total unnormalized mass given the four distinct slots.
        low=weight[group].astype(np.float64)
        outcome=(low.sum(1)[:,None]-4.*low)/3.
        self.deviation+=outcome[:,0].sum()
        self.variance+=np.square(outcome).sum()/4.
        units[src]//=fan
        units[dst]=units[s]
        units[group[:,1:]]=16
        slot[dst]=slot[s]
        root[dst]=root[s]

    def report(self):
        assert self.cursor==len(self.rows) and np.array_equal(self.counts,self.summary)
        assert self.cross.sum()==len(self.moves)
        return dict(checks=len(self.score),events=self.cursor,copies=len(self.moves),by_task=self.counts.tolist(),
                    cross_task=int(self.cross.sum()-self.cross.trace()),directions=self.cross.tolist(),
                    roulette_delta=float(self.deviation),roulette_variance=float(self.variance),
                    discarded_position=np.bincount(self.moves[:,6],minlength=4).tolist())

def replay(d,tape,bill,forks,risk,series=None):
    """Only reset positions, lane moves and the common risk table seed the replay."""
    steps=d['ticks']
    tree=d['mode']=='tree'
    assert d['mode'] in ('control','tree') and tree==(forks is not None)
    assert tape['seed']==d['seed'] and tape['bank']==d['bank']
    assert bill['n']==WIDTH and bill['ticks']==steps and bill['loss'] and steps%32==0
    assert bill['fields']==list(FIELDS) and d['slots']['fields']==list(SLOT_FIELDS)
    positions=bill['step_draws'].numpy()
    assert positions.shape==(steps//32,3) and (positions[:,1]==WIDTH*32).all()
    views=d['slots']['counts'].numpy()
    assert views.shape==(3,SIZE,len(SLOT_FIELDS)) and (views>=0).all()
    tasks=d['slots']['cells'].numpy()%5
    at,labels,cut,weights=table(tasks,risk,d,series)
    if series is not None:
        if 'history' in series:
            from catalog_proof import Check as Match
        else:
            from flow_proof import Match
        match=Match(series,d['seed'])
    def mass_for(slot,root):
        if series is None:
            return weights[slot]
        ix=np.searchsorted(series['ends'],root//WIDTH,side='left')
        return weights[ix,slot]
    if tree:
        assert np.array_equal(views,forks['slot_totals']['counts'].numpy())
        transfers=Transfers(tape,forks,steps,50 if series is None else series.get('quota',50))
    trace=tape['trace'].numpy()
    assert trace.shape==(steps,6) and np.isfinite(trace).all()
    failed=bill['rows'].numpy()
    assert failed.shape[1]==7 and np.isfinite(failed).all()
    indices,roots,slots,safety,w,scaled,mult=failed.T
    assert (np.diff(indices)>0).all() and np.isin(safety,[0,1]).all()
    assert indices[0]>=0 and indices[-1]<WIDTH*steps and (mult>=0).all()
    assert np.equal(failed[:,[0,1,2,3,6]]%1,0).all() and (abs(mult-scaled)<1+1.e-8).all()
    ends=np.searchsorted(indices//WIDTH,np.arange(steps+1))
    slot=np.full(WIDTH,-1,dtype=np.int64)
    root=slot.copy()
    units=slot.copy()
    lanes=np.arange(1,WIDTH+1,dtype=np.int64)
    totals=np.zeros((4,5),dtype=np.float64)
    count=np.zeros((4,5,4),dtype=np.int64)
    per_slot=np.zeros((3*SIZE,4),dtype=np.int64)
    mass=np.empty((steps,2))
    hashes=np.empty((steps,4),dtype=np.int64)
    fail_units=np.zeros(len(indices),dtype=np.int64)
    work=np.zeros((32,WIDTH),dtype=np.int64)
    for t in range(steps):
        ix=slice(cut[t],cut[t+1])
        lane=at[ix]%WIDTH
        slot[lane]=labels[ix]
        root[lane]=at[ix]
        units[lane]=12
        age=t-root//WIDTH
        if tree and t and not t%8:
            transfers.apply(t,age,units,slot,root,tasks,mass_for(slot,root))
            age=t-root//WIDTH
        assert age.min()>=0 and age.max()<350
        hashes[t]=slot@lanes,root@lanes,units@lanes,age@lanes
        z=mass_for(slot,root)*(units.astype(np.float32)/12)
        v=z.astype(np.float64)
        mass[t]=v.sum(),v@v
        task=tasks[slot]
        level=(units>=6).astype(np.int64)+(units>=12)+(units>12)
        key=task+level*5
        totals[0]+=np.bincount(task,weights=v,minlength=5)
        totals[1]+=np.bincount(task,weights=v*v,minlength=5)
        q=slot+SIZE*((units>=12).astype(np.int64)+(units>12))
        work[t%32]=q
        np.add.at(count[:,:,0].reshape(-1),key,1)
        done=at[cut[t+1]:cut[t+2]]%WIDTH
        np.add.at(per_slot[:,1],q[done],1)
        np.add.at(count[:,:,1].reshape(-1),key[done],1)
        rows=slice(ends[t],ends[t+1])
        bad=indices[rows].astype(np.int64)%WIDTH
        sf=safety[rows].astype(bool)
        if len(bad):
            terminal=np.zeros(WIDTH,dtype=bool)
            terminal[done]=True
            assert terminal[bad].all() and (age[bad[~sf]]==349).all()
            assert np.array_equal(root[bad],roots[rows]) and np.array_equal(slot[bad],slots[rows])
            assert np.array_equal(w[rows],v[bad])
            fail_units[rows]=units[bad]
            for j,idx in enumerate((bad,bad[sf]),2):
                np.add.at(per_slot[:,j],q[idx],1)
                np.add.at(count[:,:,j].reshape(-1),key[idx],1)
                totals[j]+=np.bincount(task[idx],weights=v[idx],minlength=5)
        if series is not None:
            match.compare(t,done,bad,sf,root,slot,units,task,z)
        if t%32==31:
            np.add.at(per_slot[:,0],work.ravel(),1)
    if series is not None:
        match.finish()
    np.testing.assert_array_equal(trace[:,:4],hashes)
    np.testing.assert_allclose(trace[:,4:],mass,rtol=1.e-11,atol=1.e-10)
    np.testing.assert_array_equal(per_slot,views[:,:,:4].reshape(-1,4))
    if tree:
        np.testing.assert_array_equal(count,forks['bucket'].numpy())
    else:
        assert not count[[0,1,3]].any()
    ref=mass[:,0].reshape(-1,32).sum(1)
    expected=w*(32*WIDTH/ref[indices.astype(np.int64)//(32*WIDTH)])
    np.testing.assert_allclose(scaled,expected,rtol=1.e-11,atol=1.e-12)
    ids,inv,qty=np.unique(roots,return_inverse=True,return_counts=True)
    assert qty.max()<=(4 if tree else 1)
    billed=np.bincount(inv.flatten(),weights=fail_units)
    assert ((billed<=12)|((billed==16)&(qty==1))).all()
    return dict(steps=int(steps*WIDTH),total_draws=len(labels),completed=len(labels)-WIDTH,
                distinct_draws=len(np.unique(labels)),by_task=count.sum(0).tolist(),
                raw_failures=len(failed),unique_failed_starts=len(ids),distinct_failed_slots=len(np.unique(slots)),
                safety=int(safety.sum()),weighted_by_task=totals.T.tolist(),mass=float(mass[:,0].sum()),
                train_step_ess=float(mass[:,0].sum()**2/mass[:,1].sum()),
                normalized_failure_weight=float(scaled.sum()),
                branches=transfers.report() if tree else None)

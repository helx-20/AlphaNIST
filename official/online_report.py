"""Replay issued starts, delayed estimates, ratios and PPO weights from raw ledgers."""
import numpy as np
import torch

from online_starts import SPAN,CAP,FIELDS,MEMORY,options
from reset_strata import STRATIFIED as STRATA,MATCHED_STRATA,reconstruct,replay_order,verify_last_task
from slot_projection import score
from slot_prior import PRIORS,LONG_PRIORS,reference
from reset_schedule import SCHEDULE,check_fraction
from risk_bands import BANDS,reference as band_reference
from nested_reset import TASK_MIX,reference as across_law
from joint_reset import ACROSS as JOINT,reference as joint_reference
from cause_tilt import TILTS,reference as cause_reference
from late_reset import LATE,cutoff,reference as late_reference
from target_reset import probabilities
from tree_slots import SLOT_FIELDS
from risk_coverage import FIELDS as COVERAGE


def versions(cells,summary,first,ticks,slots,data=None,*,method=None):
    if method is None:
        method='rms' if data is not None else 'history'
    assert (method=='rms')==(data is not None)
    mix,half=options(method)
    p,_=probabilities(cells)
    n=len(first)
    k=len(cells)
    starts=np.array([0,*range(SPAN+CAP,ticks+2,SPAN)],dtype=np.int64)
    if data is not None:
        from slot_advantage import episode_sums,replay
        assert summary['proposal']=='rms' and data.shape==(ticks//32,3,32,n)
        ledger=summary['rows'].numpy()
        energy=episode_sums(data,ledger)[:,0]
        starts,expected_laws,_,_=replay(cells,ledger,energy,ticks)
        np.testing.assert_allclose(summary['laws'].numpy(),expected_laws,atol=1e-15,rtol=1e-12)
    elif method in (*MEMORY,*PRIORS,*BANDS,*JOINT,*TILTS,*LATE,*STRATA,*LONG_PRIORS,'latetask'):
        assert (summary['proposal'],summary['mix'],summary['half'])==(method,mix,half)
    else:
        assert 'proposal' not in summary
    assert ('band_info' in summary)==(method in BANDS)
    assert summary['boundaries']==starts.tolist()
    assert summary['fields']==list(FIELDS)
    table=summary['laws']
    assert table.shape==(len(starts),k) and table.dtype==torch.float64
    torch.testing.assert_close(table[0],p,rtol=1e-13,atol=1e-16)
    assert summary['cdf'].shape==table.shape and summary['cdf'].dtype==table.dtype
    u=summary['uniforms'].numpy()
    rows=summary['rows'].numpy()
    assert rows.shape==(summary['total'],7) and rows.dtype==np.int32
    assert u.shape==(len(rows),) and np.all((0<=u)&(u<1))
    end,lane,slot,length,result,bits,ticket=rows.T
    assert ((ticket>=0)&(ticket<len(rows))).all() and (np.bincount(ticket,minlength=len(rows))==1).all()
    assert np.array_equal(lane[-n:],np.arange(n))
    assert (end[-n:]==ticks).all() and (result[-n:]==0).all() and (length[-n:]<CAP).all()
    assert np.isin(result[:-n],[1,2,3]).all() and (length[:-n]>0).all()
    assert ((length>=0)&(length<=CAP)).all() and (length[result==2]==CAP).all()
    assert ((0<=lane)&(lane<n)&(slot>=0)&(slot<k)&(end<=ticks)).all()
    assert (np.diff(end[:-n].astype(np.int64)*n+lane[:-n])>0).all()
    start=end-length
    order=lane.argsort(kind='stable')
    assert np.array_equal(start[order],np.where(lane[order]==np.roll(lane[order],1),
                                              np.roll(end[order],1),0))
    assert (start>=0).all()
    initial=(start==0)
    assert initial.sum()==n and np.array_equal(slot[initial][lane[initial].argsort()],first.numpy())
    # Fork-free paths imply unique consecutive per-lane starts and complete step exposure.
    assert int(length.sum())==n*ticks
    assert slots['fields']==list(SLOT_FIELDS)
    raw=slots['counts'].numpy()
    assert raw.shape==(3,k,len(SLOT_FIELDS)) and not raw[[0,2]].any()
    done=result>0
    for col,mask in [(0,length),(1,done),(2,result>=2),(3,result==3),(7,(result>=2)&(length<=5))]:
        assert np.array_equal(np.bincount(slot,mask,minlength=k),raw[1,:,col])
    in_order=np.empty_like(ticket)
    in_order[ticket]=np.arange(len(ticket),dtype=ticket.dtype)
    assert (np.diff(start[in_order])>=0).all()
    if method in STRATA:
        u=reconstruct(method,summary,start[in_order],n,u)
    else:
        assert 'shuffle' not in summary and 'ranks' not in summary
    ver=np.searchsorted(starts,start,side='right')-1
    assert (ver>=0).all()
    limits=np.bincount(ver,minlength=len(starts)).cumsum()
    assert summary['limits']==[0,*limits.tolist()]
    weights=bits.view(np.float32).astype(np.float64)
    assert ((weights>0)&(weights<=np.float32(1./(1-mix)))).all()
    expected=(table[0]/table).float().numpy()[ver,slot]
    assert np.array_equal(weights,expected)
    hist=torch.zeros(k,len(SLOT_FIELDS),dtype=torch.float64)
    early=np.zeros(k,np.float64)
    index=(cells.long()%5).argsort(stable=True).numpy()
    initial_index=index
    task=(cells.numpy().astype(int)%5)[slot]
    windows=[]
    for j,boundary in enumerate(starts):
        if j:
            # All starts in [a,b) have an outcome before the first use of its data.
            a,b=(j-1)*SPAN,j*SPAN
            kept=(start>=a)&(start<b)
            assert kept.any() and done[kept].all() and (end[kept]<boundary).all()
            hist.mul_(2.**(-SPAN/half))
            for col,v in enumerate((length,done,result>=2,result==3)):
                hist[:,col]+=torch.from_numpy(np.bincount(slot[kept],v[kept],minlength=k))
            if method in ('latetask','lateband'):
                early*=2.**(-SPAN/half)
                mask=kept&(length<=5)&(result==3)
                early+=np.bincount(slot[mask],minlength=k)
                arr=hist[:,:4].numpy()
                if method=='latetask':
                    within=cause_reference(cells.numpy(),arr,early,'latehazard')
                    q=torch.from_numpy(across_law(cells.numpy(),arr[:,:3],'nested',within))
                else:
                    late=arr[:,:3].copy()
                    late[:,2]=np.maximum(arr[:,3]-early,0.)
                    q=torch.from_numpy(band_reference(cells.numpy(),late,'bandtotal',summary['band_info']))
            elif method in LATE:
                early*=2.**(-SPAN/half)
                mask=kept&(length<=cutoff(method))&(result==3)
                early+=np.bincount(slot[mask],minlength=k)
                q=torch.from_numpy(late_reference(cells.numpy(),hist[:,:4].numpy(),early,method))
            elif method in TILTS:
                early*=2.**(-SPAN/half)
                mask=kept&(length<=5)&(result==3)
                early+=np.bincount(slot[mask],minlength=k)
                q=torch.from_numpy(cause_reference(cells.numpy(),hist[:,:4].numpy(),early,method))
            elif method in JOINT:
                q=torch.from_numpy(joint_reference(cells.numpy(),hist[:,:3].numpy(),method))
            elif method in BANDS:
                q=torch.from_numpy(band_reference(cells.numpy(),hist[:,:3].numpy(),method,summary['band_info'],refresh=j))
            elif method in (*PRIORS,*LONG_PRIORS):
                q=torch.from_numpy(reference(cells.numpy(),hist[:,:3].numpy(),method))
            elif data is None:
                q=probabilities(cells,score(cells,hist,'any_cost'),mix=mix,strong=method=='strong')[1]
            else:
                q=torch.from_numpy(expected_laws[j])
            torch.testing.assert_close(table[j],q,rtol=1e-12,atol=1e-15)
        chosen=ver==j
        law=table[j].numpy()
        if method in STRATA:
            index=replay_order(method,cells.numpy(),table[0].numpy(),law)
        cdf=summary['cdf'][j].numpy()
        np.testing.assert_allclose(cdf,law[index].cumsum(),rtol=0.,atol=1.e-12)
        assert cdf[-1]==1. and (np.diff(cdf)>0).all()
        section=slice(0 if j==0 else limits[j-1],limits[j])
        picks=index[np.searchsorted(cdf,u[section],side='right')]
        if method in STRATA and j==0:
            picks[:n]=initial_index[np.searchsorted(cdf,u[:n],side='right')]
        assert np.array_equal(picks,slot[in_order[section]])
        failed=chosen&(result>=2)
        w=weights[failed]
        windows.append(dict(first=int(boundary),starts=int(chosen.sum()),done=int((chosen&done).sum()),
                            steps=int(length[chosen].sum()),failed=int(failed.sum()),
                            safety=int((chosen&(result==3)).sum()),weight=float(w.sum()),
                            square=float(w@w),min_ratio=float((p/table[j]).min()),
                            max_ratio=float((p/table[j]).max()),draws=np.bincount(task[chosen],minlength=5).tolist()))
        if method in MATCHED_STRATA:
            selected=chosen&(start>0)
            last=verify_last_task(start[selected],task[selected],float(law[cells.numpy()%5==4].sum()))
            windows[-1]['rj45_batches']=last
        if method in SCHEDULE:
            alpha=check_fraction(method,j)
            tv=float(np.abs(law-p.numpy()).sum()*.5)
            assert tv<=alpha+1.e-12
            windows[-1].update(mix=alpha,tv=tv)
        if method in (*JOINT,*TASK_MIX,'latetask'):
            t=cells.numpy().astype(np.int64)%5
            windows[-1].update(task_mass=np.bincount(t,law,minlength=5).tolist(),
                               weighted_draws=np.bincount(task[chosen],weights[chosen],minlength=5).tolist(),
                               weighted_steps=np.bincount(task[chosen],weights[chosen]*length[chosen],minlength=5).tolist())
    # Sum weights within every PPO update by integrating the change at each reset.
    changes=np.bincount(start,weights,minlength=ticks+1)-np.bincount(end,weights,minlength=ticks+1)
    exposure=changes.cumsum()[:-1]
    assert ticks%32==0 and (exposure>0).all()
    mass=exposure.reshape(-1,32).sum(1)
    assert abs(mass.sum()-length@weights)<1.e-4
    bad=result>=2
    transition=(end[bad].astype(np.int64)-1)*n+lane[bad]
    roots=start[bad].astype(np.int64)*n+lane[bad]
    normalized=weights[bad]*(n*32/mass[transition//(32*n)])
    columns=np.stack((transition,roots,slot[bad],result[bad]==3,weights[bad],normalized),1)
    return windows,columns


def verify(rank,a,coverage,n,data=None,*,method=None):
    seed,ticks=a['seed'],a['ticks']
    summary=a['draw_summary']
    cells=a['slots']['cells']
    assert len(a['first'])==n and summary['seed']==seed+760000
    assert torch.equal(a['p'],summary['laws'][0]) and torch.equal(a['q'],summary['laws'][-1])
    assert torch.equal(a['draws'],torch.bincount(summary['rows'][:,2].long(),minlength=len(cells)))
    windows,expected=versions(cells,summary,a['first'],ticks,a['slots'],data,method=method)
    assert coverage['fields']==list(COVERAGE) and coverage['ticks']==ticks and coverage['n']==n and coverage['loss']
    step=coverage['step_draws'].numpy()
    assert step.shape==(ticks//32,3) and (step[:,1]==n*32).all()
    rows=coverage['rows'].numpy().copy()
    assert rows.shape==(len(expected),7) and np.isfinite(rows).all()
    assert np.array_equal(rows[:,:5],expected[:,:5])
    np.testing.assert_allclose(rows[:,5],expected[:,5],rtol=1e-10,atol=1e-11)
    assert ((rows[:,6]>=0)&(rows[:,6]%1==0)&(np.abs(rows[:,6]-rows[:,5])<=1+1.e-9)).all()
    rows[:,1]+=rank*(ticks+1)*n
    rows[:,2]+=rank*len(cells)
    return windows,rows


def measures(rows,ticks,n):
    """Keep raw p/q and the actual rank/rollout-normalized loss coefficient distinct."""
    from admitted_mass import coefficient_stats
    j,roots,slot,safe,ratio,weight,_=rows.T
    length=j.astype(np.int64)//n-roots.astype(np.int64)//n%(ticks+1)+1
    assert ((length>0)&(length<=CAP)).all()
    assert len(np.unique(roots))==len(roots) and (length[safe==0]==CAP).all()
    groups=dict(any=length>0,safety=safe==1,timeout=safe==0,later_safety=(safe==1)&(length>5))
    out={}
    for name,mask in groups.items():
        root=roots[mask].astype(np.int64)
        slots=slot[mask].astype(np.int64)
        out[name]={}
        for k,v in [('reset',ratio),('loss',weight.astype(np.float32).astype(float))]:
            out[name][k]=coefficient_stats(root,slots,v[mask],None)
    return out

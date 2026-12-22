"""Equal-cost proposal comparison using complete eligible starts, without policy feedback."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

from online_starts import SPAN,CAP,HALF,MIX,PSEUDO
from online_report import verify
from target_reset import probabilities
from state_risk import load,digest
from search_trial import Trial


# actual uses the exact logged q. loss additionally uses the PPO normalization.
NAMES=('actual','uniform','success_factor','loss')
GROUPS=('failed','safety','later_safety','timeout','no_success')


def alternatives(cells,logs):
    """Update from the same completed cohorts as the issued law. Never look ahead."""
    begin=np.array(logs['boundaries'])
    q=logs['laws'].numpy()
    p=probabilities(cells)[0].numpy()
    task=cells.long()%5
    k=len(cells)
    end,_,slot,length,result,_,_=logs['rows'].numpy().T
    start=end-length
    h=torch.zeros(k,3,dtype=torch.float64)
    known=np.zeros((k,2),dtype=np.int64)
    adjusted=np.empty_like(q)
    hard=np.zeros_like(q,dtype=bool)
    assert begin[0]==0 and np.array_equal(begin[1:],SPAN*np.arange(1,len(begin))+CAP)
    for j,t in enumerate(begin):
        if j:
            prev=(start>=(j-1)*SPAN)&(start<j*SPAN)
            assert (end[prev]<t).all() and (result[prev]!=0).all()
            h.mul_(2.**(-SPAN/HALF))
            new=np.stack([np.bincount(slot[prev],v[prev],minlength=k)
                          for v in (length,result>0,result>=2)],axis=1)
            h+=torch.from_numpy(new)
            known+=new[:,1:].astype(np.int64)
        hard[j]=(known[:,0]>=32)&(known[:,0]==known[:,1])
        cost,n,bad=h.T
        all_cost,total,failed=h.new_zeros((5,3)).index_add_(0,task,h)[task].T
        prob=(bad+PSEUDO*(failed+1)/(total+100))/(n+PSEUDO)
        duration=(cost+PSEUDO*(all_cost+640)/(total+10))/(n+PSEUDO)
        assert ((prob>0)&(prob<1)).all()
        for factor,actual in [(1.,True),(1-prob,False)]:
            score=(factor*prob/duration).sqrt()
            proposal=probabilities(cells,score,mix=MIX)[1].numpy()
            if actual:
                np.testing.assert_allclose(q[j],proposal,atol=1.e-15,rtol=1.e-12)
            else:
                adjusted[j]=proposal
    np.testing.assert_allclose(adjusted[0],p,atol=1.e-15,rtol=1.e-12)
    return p,q,adjusted,hard


def project(length,flags,hard,ratio,weight):
    """ratio is candidate/issued, weight is target/candidate, for each observed start."""
    assert (length>0).all() and (ratio>0).all() and (weight>0).all()
    cost=float(length.sum())
    raw=ratio*(cost/float(length@ratio))
    result=[cost,float(raw.sum()),float(raw[hard].sum()),float(raw[hard]@length[hard])]
    for flag in flags:
        z=raw[flag]
        m=z*weight[flag]
        result.extend((float(z.sum()),float(m.sum()),float(m@weight[flag])))
    v=np.asarray(result)
    assert np.isfinite(v).all() and (v>=0).all()
    assert abs(v[4]-v[7]-v[13])<1.e-7 and v[16]<=v[4]+1.e-7
    return v


def describe(row):
    out=dict(actions=int(row[0]),starts=row[1],no_success_starts=row[2],no_success_actions=row[3])
    for group,(count,mass,square) in zip(GROUPS,row[4:].reshape(-1,3),strict=True):
        ess=mass*mass/square if square else 0.
        assert ess<=count+1.e-6
        out[group]=dict(count=count,mass=mass,square=square,ess=ess)
    return out


def eligible(start,result,ticks):
    mask=start<=ticks-CAP
    assert (start>=0).all() and (result[mask]>0).all()
    return mask


def analyze(a,b):
    """Version is assigned at issue. Include start == ticks-CAP, even for timeouts."""
    ticks=a['ticks']
    n=len(a['first'])
    _,charges=verify(0,a,b,n)
    logs=a['draw_summary']
    boundaries=np.array(logs['boundaries'])
    p,q,alt,never=alternatives(a['slots']['cells'],logs)
    end,lane,slot,length,result,bits,_=logs['rows'].numpy().T
    start=end-length
    include=eligible(start,result,ticks)
    version=np.searchsorted(boundaries,start,side='right')-1
    bad=result>=2
    assert np.array_equal(charges[:,0],(end[bad].astype(np.int64)-1)*n+lane[bad])
    loss=np.ones(len(start),dtype=float)
    loss[bad]=charges[:,5].astype(np.float32)
    issued=bits.view(np.float32).astype(float)
    out=[]
    strata=[]
    for j,t in enumerate(boundaries):
        use=include&(version==j)
        if not use.any():
            continue
        x=slot[use]
        y=result[use]
        l=length[use]
        h=never[j,x]
        flags=(y>=2,y==3,(y==3)&(l>5),y==2,(y>=2)&h)
        same=np.ones(len(x))
        spec=[(same,issued[use]),(p[x]/q[j,x],same),
              (alt[j,x]/q[j,x],p[x]/alt[j,x]),(same,loss[use])]
        rows=np.stack([project(l,flags,h,r,w) for r,w in spec])
        # A common target implies equal first moments before scaling by candidate cost.
        for k,(r,w) in enumerate(spec[:3]):
            np.testing.assert_allclose(r*w,p[x]/q[j,x],rtol=6.e-8,atol=0.)
            assert abs(rows[k,0]-l.sum())<1.e-8
        if j==0:
            np.testing.assert_allclose(rows[:3],np.broadcast_to(rows[0],rows[:3].shape),rtol=1.e-10,atol=1.e-8)
        np.testing.assert_array_equal(rows[0,4::3],rows[-1,4::3])
        out.append(rows)
        strata.append(dict(first=int(t),last=int(min(ticks-CAP,boundaries[j+1]-1 if j+1<len(q) else ticks-CAP)),
                           no_success_slots=int(never[j].sum()),actions=int(l.sum()),starts=len(l),
                           failures={key:dict(zip(('count','mass','square'),v[4:7],strict=True))
                                     for key,v in zip(NAMES,rows,strict=True)}))
    totals=np.sum(out,axis=0)
    np.testing.assert_array_equal(totals[:,0],np.full(len(NAMES),length[include].sum()))
    assert totals[0,1]==include.sum() and totals[0,4]==(include&bad).sum()
    for k,w in [(0,issued),(3,loss)]:
        mass=w[bad&include]
        np.testing.assert_allclose(totals[k,5:7],[mass.sum(),mass@mass],rtol=1.e-12,atol=1.e-8)
    omitted=dict(starts=int((~include).sum()),done=int(((~include)&(result>0)).sum()),
                 failures=int((bad&~include).sum()),actions=int(length[~include].sum()))
    assert omitted['actions']+totals[0,0]==n*ticks
    return totals,dict(seed=a['seed'],excluded=omitted,windows=strata)


def combine(totals):
    """Sum both moments across workers and versions before evaluating concentration."""
    pooled=np.sum(totals,axis=0)
    result={k:describe(row) for k,row in zip(NAMES,pooled,strict=True)}
    for k in ('actual','uniform','success_factor'):
        for key in GROUPS:
            ref=result['uniform'][key]
            v=result[k][key]
            for col in ('count','ess'):
                v[col+'_over_uniform']=v[col]/ref[col] if ref[col] else None
    return result


def run(target,seed,updates):
    trial=Trial('history',seed,updates)
    path=Path(trial.stem+'.json')
    ref=json.loads(path.read_text())
    assert ref['name']=='history' and ref['stem']==trial.stem and ref['arm']=='control'
    assert ref['updates']==updates and ref['entropy']==0 and ref['solver_faults']==0
    folder=trial.folder(target)
    rows=[]
    ranks=[]
    for s,record in zip(trial.seeds,ref['ranks'],strict=True):
        main=folder/f'control-{s}.pt'
        billing=folder/f'coverage-control-{s}.pt'
        assert digest(main)==record['record'] and digest(billing)==record['coverage']
        a,b=load(main),load(billing)
        assert a['ticks']==updates*32 and a['seed']==record['seed']==s
        assert a['bank']==record['bank']==digest(folder/f'catalog-{s}.pt')
        assert torch.equal(load(folder/f'catalog-{s}.pt')['cells'].long(),a['slots']['cells'].long())
        summary,worker=analyze(a,b)
        rows.append(summary)
        ranks.append(worker)
    all_rows=combine(rows)
    for label,key in [('actions','steps'),('failures','failed')]:
        v=all_rows['actual']['actions'] if label=='actions' else all_rows['actual']['failed']['count']
        assert v+sum(r['excluded'][label] for r in ranks)==ref['total'][key]
    return dict(source=digest(path),stem=trial.stem,updates=updates,horizon=CAP,
                last_start=updates*32-CAP,mixture=MIX,pseudo=PSEUDO,
                summary=all_rows,workers=ranks)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])),indent=2,allow_nan=False))

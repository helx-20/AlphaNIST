"""Compare rules over the same labeled pool. Do not impute outcomes after changing eligibility."""
from collections import defaultdict
import numpy as np
import torch
from refit_head import fields
from refit_panels import iterate,top,NAMES,AGES
from fork_axis_fit import response,scores,SCALES,RULES

MASKS=RULES+('common','raw_only','scaled_only')
COUNTS=('n','d','gear','peg16','peg12','rod8','rj45',*SCALES)
META=('eligible','observed','taken','missing','ties','obs_taken','obs_ties','intersect','obs_intersect')
PAIRS=((2,1),(1,0),(2,0))
SEED=7628252


def nomination(pool,src,score):
    """Same shuffled order, separate positive cutoffs. No labels on full-pool nominations."""
    assert score.ndim==2 and score.size(1)==3 and torch.isfinite(score).all()
    assert len(src)==len(src.unique()) and torch.isin(src,pool).all()
    assert len(pool)==len(pool.unique())
    obs=pool[torch.isin(pool,src)]
    assert len(obs)==len(src)
    actual=[]
    ranked=[]
    counts=[]
    for s in score.T:
        chosen,tie=top(pool,s)
        keep,ot=top(obs,s)
        mask=torch.isin(src,keep)
        assert int(mask.sum())==len(keep) and len(keep)<=len(chosen)<=24
        missing=int((~torch.isin(chosen,src)).sum())
        assert len(chosen)-missing<=len(keep)
        counts.append([len(pool),len(obs),len(chosen),missing,int(tie),len(keep),int(ot),0,0])
        actual.append(mask)
        ranked.append(chosen)
    a,b=actual[1:]
    m=torch.stack(actual+[a&b,a&~b,b&~a],0)
    for j in range(3):
        counts[j][7]=int(torch.isin(ranked[1],ranked[j]).sum())
        counts[j][8]=int((actual[1]&actual[j]).sum())
    assert counts[2][8]==int(m[3].sum())
    return m,np.array(counts)


def evidence(mask,delta,d,task,rate):
    assert delta.shape==(len(d),4) and (d>=1).all()
    assert task.dtype==torch.long and task.shape==d.shape
    assert np.isfinite(rate).all() and min(rate)>0
    z=delta/torch.tensor([rate[0],rate[0],rate[1],rate[1]],dtype=torch.double)-d[:,None]
    x=torch.cat((torch.ones_like(d[:,None]),d[:,None],
                 torch.nn.functional.one_hot(task,5).double(),z),1)
    out=mask.double()@x
    assert out.shape==(len(MASKS),len(COUNTS)) and torch.isfinite(out).all()
    t=mask.double()@((x[:,2:7,None]*z[:,None,:]).flatten(1))
    t=t.reshape(len(MASKS),5,4)
    torch.testing.assert_close(t.sum(1),out[:,-4:],atol=1.e-7,rtol=1.e-9)
    torch.testing.assert_close(out[1:3],out[3][None]+out[4:6],atol=1.e-7,rtol=1.e-9)
    torch.testing.assert_close(t[1:3],t[3][None]+t[4:6],atol=1.e-7,rtol=1.e-9)
    assert (out[:,0]==out[:,2:7].sum(1)).all()
    return out.numpy(),t.numpy()


def retained(jobs,docs,old,fit):
    a,b,meta=fit
    rates=meta['prices']
    bucket=defaultdict(list)
    for k,i,j,r,f,(y,w,_,_,_,_,pool,_) in iterate(jobs,docs,valid=True):
        p=f['panel']
        ages=torch.full_like(p['v'],r['at'],dtype=torch.long)
        u=fields(old['model'],p['x'],p['v'],ages)
        score=scores(a,b,u,p['origin'].double(),rates)
        mask,meta0=nomination(pool,f['src'],score)
        v,_=response(r,k)
        tasks=torch.tensor([int(e[2]) for e in r['forks']])
        m,t=evidence(mask,v,y[:,1],tasks,rates)
        bucket[k,r['at']].append((i,j,m,t,meta0))
    out={}
    for k,name in enumerate(NAMES):
        for t in AGES[k]:
            group=bucket[k,t]
            n=(16,32)[k]
            assert len(group)==2*n
            assert all(g[1]==j%2 and g[0]==group[2*(j//2)][0] for j,g in enumerate(group))
            assert len({g[0] for g in group})==n
            out[name+'_'+str(t)]=tuple(np.stack(q).reshape((n,2)+q[0].shape).sum(1)
                                      for q in list(zip(*group,strict=True))[2:])
    return out


def totals(group):
    m,t,c=group
    n=len(m)
    cap=n*48
    assert len(c)==len(t)==n
    assert np.all(m[:,:3,0]==c[:,:,5]) and np.all(m[:,:3,0]<=48)
    z=m.sum(0)
    np.testing.assert_allclose(z[1]-z[2],z[4]-z[5],rtol=1.e-9,atol=1.e-7)
    return dict(batches=n,capacity=cap,
       observed={k:dict(zip(COUNTS,v.tolist())) for k,v in zip(MASKS,z)},
       task={k:v.tolist() for k,v in zip(MASKS,t.sum(0))},
       slots={k:(v[-4:]/cap).tolist() for k,v in zip(MASKS,z)},
       ranks={k:dict(zip(META,v.tolist())) for k,v in zip(RULES,c.sum(0))})


def joint(rows,reps=5000):
    g=np.random.default_rng(SEED)
    y=np.zeros((reps+1,3,4))
    count=0
    for x,_,_ in rows:
        n=len(x)
        draw=g.multinomial(n,np.full(n,1./n),size=reps)
        a=x[:,:3,-4:]
        y[0]+=a.sum(0)
        y[1:]+=(draw@a.reshape(n,12)).reshape(reps,3,4)
        count+=48*n
    y/=count
    delta=np.stack([y[:,i]-y[:,j] for i,j in PAIRS],axis=1)
    np.testing.assert_allclose(delta[:,2],delta[:,0]+delta[:,1],atol=1.e-10)
    se=delta[1:].std(0,ddof=1)
    assert (se>0).all() and np.isfinite(delta).all()
    b=float(np.quantile(np.abs((delta[1:]-delta[0])/se).max((1,2)),.95))
    u={}
    for ix,(i,j) in enumerate(PAIRS):
        k=RULES[i]+'_minus_'+RULES[j]
        u[k]={}
        for h,name in enumerate(SCALES):
            v=delta[0,ix,h]
            gap=se[ix,h]*b
            u[k][name]=dict(value=float(v),joint=[float(v-gap),float(v+gap)],
                            single=np.quantile(delta[1:,ix,h],[.025,.975]).tolist())
    return dict(reps=reps,seed=SEED,items=12,critical=b,tests=u)


def table(groups):
    whole=tuple(np.concatenate(u,0) for u in zip(*groups.values(),strict=True))
    return dict(total=totals(whole),by_age={k:totals(x) for k,x in groups.items()},inference=joint(list(groups.values())))

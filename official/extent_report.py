"""Coverage, corrected cumulative cost and influence for rank intervals beyond 24."""
from pathlib import Path
import numpy as np
import torch
import json,sys
from cycle_rule import POP,MAX,TIMES
from fork_head_report import check_panel,read,sha,PREFIX,PIN,CODE
from fork_range import allocate,summarize,NAMES
from fork_extent import estimate,delta

PROOF='92106e930595e37be272a44ba4641b034da984e1934691cb51c0a77019846d45'
SEED=764552
REPS=10000
METHODS=('weighted','residual')


def one(z,data,base):
    panel=z['panel']
    ids,lab,known,sampled,ties=allocate(panel)
    counts,tie=summarize(panel)
    assert not ties.any() and not tie.any()
    assert np.array_equal(np.sort(ids[known|sampled]),data[:,0])
    assert np.array_equal(np.sort(ids[known]),data[data[:,9:12].any(1),0])
    assert np.array_equal(np.sort(ids[sampled]),data[data[:,8].astype(bool),0])
    n=len(ids)
    assert MAX<=n<=POP
    obs=np.full((n,2),np.nan)
    ok=known|sampled
    lookup=np.searchsorted(data[:,0],ids[ok])
    obs[ok]=np.c_[data[lookup,4:6].mean(1),data[lookup,6]]
    p=panel['y'][ids].double().numpy()
    weights=panel['origin'][ids].double().numpy()
    pred=np.c_[p[:,1],weights**2*p[:,0]]
    np.testing.assert_allclose(pred[ok,1],data[lookup,3]**2*data[lookup,12])
    np.testing.assert_allclose(pred[ok,0],data[lookup,13])
    amt=estimate(lab,obs,known,sampled,pred)
    assert (amt[:,0,2]==0).all()
    np.testing.assert_allclose(amt[0,0],amt[1,0])
    np.testing.assert_allclose(amt[0,0,:2]/POP,base[[3,7]],rtol=1.e-10)
    assert lab.min()==0
    # Weight concentration here refers only to the random correction.
    k=np.bincount(lab[sampled&~known],minlength=len(NAMES))
    wt=n/MAX
    expanded=np.c_[k*wt,k*wt**2,wt*(k>0)]
    return np.r_[base[:2],amt.flatten()],np.c_[counts,expanded]


def read_all(jobs,centers,proof):
    assert sha(centers)==PIN and sha(proof)==PROOF
    tables=torch.load(centers,map_location='cpu',weights_only=True)['tables']
    ref=json.loads(proof.read_bytes())
    assert ref['batches']==64 and ref['source']==CODE and ref['version']=='fz10'
    rows=[]
    roster=[]
    for i,rec in enumerate(ref['raw']):
        index,j=4000+i//2,i%2
        stem='FzJudge'+('First' if index<4032 else 'Second')+'fz10'
        job=jobs/stem
        assert sha(job/'freeze.sha')==CODE
        r,h=read(job/PREFIX,index,j,'judge')
        f=job/PREFIX/f'fit-{index}-{j}.pt'
        assert rec==dict(index=index,rank=j,sha=h,file=sha(f),random=r['random'])
        panel=torch.load(f,map_location='cpu',weights_only=True)
        base,data=check_panel(r,panel,tables,False)
        record,count=one(panel,data,base)
        roster.append(count)
        rows.append(record)
    return (np.stack(rows).reshape(16,4,2,-1).mean(2).transpose(1,0,2),
            np.stack(roster).reshape(16,4,2,5,9),ref['statistics']['comparisons']['all']['head']['net'])


def describe(x):
    num=x.sum((0,1,2))
    high=x[:,:,:,:,8].max((0,1,2))
    out={}
    for name,row,mx in zip(NAMES,num,high,strict=True):
        n,k,e,h,r,c,a,b,_=row
        out[name]=dict(total=int(n),certain=int(k),expected=e,random=int(h),extra_mean=r,extra=int(c),
                       weight_sum=a,weight2=b,maximum=mx,effective=a*a/b if b else None,
                       covered=float((k+c)/n) if n else None)
    return out

def analyze(x,base_net,reps=REPS):
    assert x.shape==(4,16,32)
    def calc(x):
        c,v=x[...,0,None,None],x[...,1,None,None]
        u=x[...,2:].reshape(*x.shape[:-1],2,5,3)
        assert (c>0).all() and (v>0).all()
        return delta(c,v,u,128,POP)
    mean=x.mean((0,1))
    point=calc(mean)
    np.testing.assert_allclose(point[:,0,0],base_net,atol=2.e-14,rtol=0.)
    rng=np.random.default_rng(SEED)
    sims=[]
    for j in range(0,reps,250):
        idx=rng.integers(0,16,size=(min(reps-j,250),4,16))
        sims.append(calc(x[np.arange(4)[None,:,None],idx].mean((1,2)))[...,:2])
    sims=np.concatenate(sims)
    # One fully measured contrast up to 24, then 2 methods x 4 bands x (cumulative, additional).
    se=sims.std(0,ddof=1)
    assert np.isfinite(se).all() and (se>0).all()
    radius=float(np.quantile(np.max(np.abs(sims-point[...,:2])/se,axis=(1,2,3)),.95))
    # Drop each two-rank batch while retaining equal weights of decision times.
    loo=calc(mean+(x.mean(1,keepdims=True)-x)/60.)[...,:2]
    table={}
    for j,name in enumerate(METHODS):
        rows=table[name]={}
        increments=mean[2:].reshape(2,5,3)[j]
        for k,band in enumerate(NAMES):
            d,g,_=increments[k]/POP
            rows[band]=dict(cost=d,gain=g,naive=point[j,k,2],correction=point[j,k,3])
            for h,key in enumerate(('total','added')):
                y=point[j,k,h]
                b=float(se[j,k,h])
                vals=loo[:,:,j,k,h]
                rows[band][key]=dict(value=float(y),se=b,joint=[y-radius*b,y+radius*b],
                                     single=np.quantile(sims[:,j,k,h],[.025,.975]).tolist(),
                                     leave_one=[float(vals.min()),float(vals.max())])
    return dict(ref=mean[:2].tolist(),comparisons=table,family=17,multiplier=radius,
                replicates=reps,seed=SEED)


def run(jobs,centers,proof):
    data,roster,base=read_all(jobs,centers,proof)
    return dict(proof=PROOF,center=PIN,boundary_ties=[0]*6,total=describe(roster),
                by_age={str(t):describe(roster[:,i:i+1]) for i,t in enumerate(TIMES)},
                stats=analyze(data,base),batch=data.tolist())


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=1,allow_nan=False))

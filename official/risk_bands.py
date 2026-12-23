"""Empirical reset risk in fixed first-observation strata, computed on the CPU."""
import hashlib
import numpy as np
import torch
from nested_reset import TASK_MIX,reference as task_reference
from reset_schedule import SCHEDULE,check_fraction
from bounded_reset import LIMITS,from_knots


# Weight of the stratum when smoothing the individual slot, and ranking variable.
FIRST_BANDS={'bandweak':(8,'safety'),'band':(32,'safety'),
       'bandfirm':(128,'safety'),'bandtotal':(32,'any')}
LONG_BANDS={'bandlong':(32,'any'),'bandvar':(32,'any')}
BANDS={**FIRST_BANDS,**LONG_BANDS,'bandstrata':FIRST_BANDS['bandtotal'],
       'lateband':FIRST_BANDS['bandtotal'],**{m:(32,'any') for m in (*LIMITS,*SCHEDULE,*TASK_MIX)}}
CUTS=(1,5,10,25,50)
CATEGORIES=6


def checksum(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def groups(cells,probs,method):
    assert cells.ndim==1 and cells.device.type==probs.device.type=='cpu'
    assert probs.shape==(len(cells),3) and torch.isfinite(probs).all() and (probs>=0).all()
    torch.testing.assert_close(probs.sum(1),torch.ones_like(probs[:,0]),atol=2e-6,rtol=0.)
    v=probs[:,1].double()
    if BANDS[method][1]=='any':
        v=v+probs[:,2].double()
    g=torch.full_like(cells,-1,dtype=torch.int64)
    for task in range(5):
        ids=torch.where(cells%5==task)[0]
        assert ids.numel()>0
        index=ids[torch.argsort(v[ids],descending=True,stable=True)]
        cuts=(len(ids)*torch.tensor(CUTS)+99)//100
        g[index]=torch.bucketize(torch.arange(len(ids)),cuts,right=True)
    assert ((g>=0)&(g<CATEGORIES)).all()
    return g


def score(cells,h,method,info):
    strength,_=BANDS[method]
    g=info['groups']
    assert h.dtype==torch.float64 and h.shape==(len(cells),3) and g.shape==cells.shape
    task=cells.long()%5
    band=g*5+task
    length,count,failed=h.T
    assert ((failed>=0)&(failed<=count)&(length>=count)&(length<=350*count+1.e-6)).all()
    def totals(index,size):
        return h.new_zeros((size,3)).index_add_(0,index,h)[index].T
    a,b,c=totals(task,5)
    rate=(c+1)/(b+100)
    cost=(a+640)/(b+10)
    a,b,c=totals(band,5*CATEGORIES)
    rate=(c+32*rate)/(b+32)
    cost=(a+32*cost)/(b+32)
    mass=failed+strength*rate
    if method=='bandvar':
        mass=mass*(1-mass/(count+strength))
    return (mass/(length+strength*cost)).sqrt()


def reference(cells,h,method,info,*,refresh=None):
    """Recompute all boundaries and proposal masses with a sorted NumPy reference."""
    if method in ('bandstrata','lateband'):
        method='bandtotal'
    out=np.empty(len(cells))
    prob=info['probabilities'].numpy().astype(np.float64)
    value=prob[:,1]+(prob[:,2] if method in ('bandtotal','bandlong','bandvar',*LIMITS,*SCHEDULE,*TASK_MIX) else 0)
    w=32 if method in (*SCHEDULE,*TASK_MIX) else dict(bandweak=8,band=32,bandfirm=128,bandtotal=32,bandlong=32,bandvar=32,bandfloor=32,bandlimit=32)[method]
    for task in range(5):
        i=np.flatnonzero(cells%5==task)
        i=i[np.lexsort((i,-value[i]))]
        t,n,f=h[i].sum(axis=0)
        task_rate=(f+1)/(n+100)
        task_cost=(t+640)/(n+10)
        boundaries=np.ceil(np.asarray([0,1,5,10,25,50,100])*len(i)/100).astype(int)
        for band,(lo,hi) in enumerate(zip(boundaries,boundaries[1:])):
            k=i[lo:hi]
            assert (info['groups'].numpy()[k]==band).all()
            t,n,f=h[k].sum(axis=0)
            rate=(f+32*task_rate)/(n+32)
            cost=(t+32*task_cost)/(n+32)
            visits=h[k,1]+w
            risk=(h[k,2]+w*rate)/visits
            if method=='bandvar':
                risk*=((h[k,1]-h[k,2])+w*(1-rate))/visits
            out[k]=np.sqrt(risk/((h[k,0]+w*cost)/visits))
        if method in LIMITS:
            out[i]=from_knots(out[i],LIMITS[method])
        elif method in SCHEDULE:
            assert refresh is not None and refresh>=1
            alpha=check_fraction(method,refresh)
            out[i]=.2*((1-alpha)/len(i)+alpha*out[i]/out[i].sum())
        else:
            out[i]=.1/len(i)+.1*out[i]/out[i].sum()
        assert abs(out[i].sum()-.2)<1.e-12
    if method in TASK_MIX:
        return task_reference(cells,h,method,out)
    return out


@torch.no_grad()
def evaluate(path,ref,x):
    from cause_risk import network
    from search_trial import SAFETY
    from state_risk import digest,load
    assert digest(path)==SAFETY and load(path)['summary']['sampling']['k']==63
    assert x.device.type=='cpu' and x.dtype==torch.float32 and x.shape==(8192,294)
    assert torch.isfinite(x).all()
    # Module construction advances the CPU random stream. Restore it on exit.
    with torch.random.fork_rng(devices=[]):
        return network(path,ref)(x).softmax(1)


def prepare(folder,ref,parts,cells,method,bank,seed):
    from search_trial import SAFETY
    assert len(parts)==2 and all(p.shape==(4096,294) for p in parts)
    x=torch.cat(parts)
    probs=evaluate(folder/'StableEqual20.pt',ref,x)
    g=groups(cells,probs,method)
    return dict(features=x,probabilities=probs,groups=g,model=SAFETY,bank=bank,seed=seed,
                feature_sha=checksum(x),probability_sha=checksum(probs),group_sha=checksum(g))


def verify(folder,saved,cells,method,bank,seed):
    from search_trial import SAFETY
    from state_risk import load
    d=saved
    assert d['model']==SAFETY and d['bank']==bank and d['seed']==seed
    probs=d['probabilities']
    assert d['probability_sha']==checksum(probs) and d['feature_sha']==checksum(d['features'])
    assert d['group_sha']==checksum(d['groups'])
    ref=load(folder/'StableScale20.pt')['summary']
    current=evaluate(folder/'StableEqual20.pt',ref,d['features'])
    torch.testing.assert_close(current,probs,rtol=1e-5,atol=1e-6)
    assert torch.equal(groups(cells,probs,method),d['groups'])
    assert torch.equal(groups(cells,current,method),d['groups'])
    used=5*d['groups']+cells.long()%5
    return dict(model=SAFETY,feature_sha=d['feature_sha'],probability_sha=d['probability_sha'],
                group_sha=d['group_sha'],groups=torch.bincount(used,minlength=30).view(6,5).T.tolist(),
                score_error=float((current-probs).abs().max()))

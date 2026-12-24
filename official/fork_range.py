"""Fixed rank intervals and their coverage. The input panel predates all suffix outcomes."""
import numpy as np

BOUNDS=(24,48,96,192,3840)
NAMES=('1-24','25-48','49-96','97-192','193+')
MAX=24


def assign(ids,head,weighted,per_step):
    """The order in ids is the random permutation. Break target ties by physical lane."""
    ids=np.asarray(ids)
    n=len(ids)
    profiles=np.stack([head,weighted,per_step],axis=1)
    assert profiles.shape==(n,3) and np.isfinite(profiles).all()
    assert n==len(np.unique(ids)) and n<=BOUNDS[-1]
    if not n:
        return np.zeros(0,int),np.zeros(0,bool),np.zeros(6,bool)
    k=min(n,MAX)
    # Every item guaranteed observed for all permutations, boundary ties excluded.
    known=(profiles>=np.partition(profiles,n-k,axis=0)[n-k]).copy()
    for j in range(3):
        if known[:,j].sum()>k:
            known[:,j]&=profiles[:,j]>profiles[known[:,j],j].min()
    order=np.lexsort((ids,-profiles[:,0]))
    rank=np.empty(n,int)
    rank[order]=np.arange(1,n+1)
    h=profiles[order,0]
    tie=np.array([t<n and h[t-1]==h[t] for t in BOUNDS[:-1]])
    old=np.sort(-profiles,axis=0)
    tied=np.array([n>k and old[k-1,j]==old[k,j] for j in (1,2)])
    tie=np.r_[tie,tied]
    return np.searchsorted(BOUNDS,rank),known.any(1),tie


def allocate(panel):
    lead=panel['order'][256:]
    ids=lead[panel['active'][lead]].numpy()
    w=panel['origin'][ids].double().numpy()
    p=panel['p'][ids].double().numpy()
    raw=w*w*p*(1.-p)
    step=raw/np.maximum(8.,panel['estimate'][ids].numpy())
    head=panel['score'][ids].numpy()
    loc,known,tie=assign(ids,head,raw,step)
    random=np.arange(len(ids))<MAX
    return ids,loc,known,random,tie


def summarize(panel):
    ids,loc,known,random,tied=allocate(panel)
    n=len(ids)
    count=lambda b:np.bincount(loc[b],minlength=len(BOUNDS))
    total=count(np.ones(n,bool))
    sure=count(known)
    pi=min(MAX,n)/n if n else 1.
    stats=np.stack([total,sure,pi*total,count(random),pi*(total-sure),count(random&~known)],1)
    return stats,tied

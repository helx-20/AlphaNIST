"""Leave the entire index out of the early label. Exchange whole slots within repeat count."""
from pathlib import Path
import json,sys
import numpy as np
from probe_stats import intervals
from nine_stats import METHODS,FIRST,LAST,N,TASKS

PAIRS=(('A','DR'),('CR','MR'),('F','DR'),('A','CR'))
LABELS=('other_left','other_right','tie','single')
SEED=979913


def classify(early,slots):
    assert slots.ndim==1 and early.shape==(len(slots),len(PAIRS))
    assert early.dtype.kind=='i'
    _,ix,n=np.unique(slots,return_inverse=True,return_counts=True)
    sums=np.zeros((len(n),len(PAIRS)),np.int64)
    np.add.at(sums,ix,early)
    other=sums[ix]-early
    return np.where(n[ix,None]==1,3,np.where(other>0,0,np.where(other<0,1,2))),ix,n


def score(diff,slots,rng,reps):
    early=diff[:,:4].sum(1)
    late=diff[:,4:]
    delta=late.sum(1)
    assert late.shape==(len(slots),4,4)
    label,ix,n=classify(early,slots)
    positive=label==0
    negative=label==1
    # By slot. Columns: label counts, total score, score if switching from each default.
    acc=np.zeros((len(n),20),np.float64)
    np.add.at(acc,ix,np.column_stack([positive,negative,delta,delta*positive,-delta*negative]))
    tab=np.zeros((4,4,4),np.int64)
    for code in range(4):
        yes=label==code
        tab[:,code,0]=yes.sum(0)
        tab[:,code,1]=np.stack([np.bincount(ix,weights=v,minlength=len(n))>0 for v in yes.T]).sum(1)
        for col,sign in [(2,1),(3,-1)]:
            tab[:,code,col]=((late==sign)&yes[:,None]).sum((0,1))
    assert (tab[:,:,0].sum(1)==len(slots)).all()
    assert np.array_equal((tab[:,:,2]-tab[:,:,3]).sum(1),delta.sum(0))
    bins=[(size,np.flatnonzero(n==size)) for size in np.unique(n)]
    out=np.zeros((reps+1,16))
    for start in range(0,reps+1,300):
        block=out[start:start+300]
        count=rng.multinomial(len(n),np.full(len(n),1./len(n)),size=len(block)-int(start==0))
        if start==0:
            count=np.vstack([np.ones((1,len(n)),np.int64),count])
        num=count@n
        assert np.min(num)>0
        expected=np.zeros((len(block),8))
        raw=count@acc[:,12:]
        for size,indices in bins:
            w=count[:,indices]
            v=w@acc[indices,:12]
            total=size*w.sum(1,keepdims=True)
            d=np.divide(v[:,8:],total,out=np.zeros_like(v[:,8:]),where=total>0)
            expected[:,:4]+=v[:,:4]*d
            expected[:,4:]-=v[:,4:8]*d
        block[:]=np.column_stack([raw,raw-expected])/(4*num[:,None])
    # First row uses every original slot once, last window averaged over four models.
    np.testing.assert_allclose(out[0,:4]*len(slots),(tab[:,0,2]-tab[:,0,3])/4.,atol=1e-10)
    np.testing.assert_allclose(out[0,4:8]*len(slots),(tab[:,1,3]-tab[:,1,2])/4.,atol=1e-10)
    return out,tab,len(n)


def analyze(y,slots,reps=5000):
    assert slots.shape[:2]==(5,5) and y.shape==(*slots.shape,8,9)
    assert np.isin(y,range(6)).all() and y.dtype.kind in 'iu'
    v={k:(y[...,j]==0).astype(np.int8) for j,k in enumerate(METHODS)}
    delta=np.stack([v[l]-v[r] for l,r in PAIRS],-1)
    rng=np.random.default_rng(SEED)
    draws=np.zeros((reps+1,16))
    table=np.zeros((5,4,4,4),np.int64)
    unique=0
    for b,t in np.ndindex(5,5):
        x,tab,u=score(delta[b,t],slots[b,t],rng,reps)
        draws+=x*slots.shape[2]
        table[t]+=tab
        unique+=u
    np.testing.assert_array_equal(delta[:,:,:,4:].sum((0,2,3)),(table[:,:,:,2]-table[:,:,:,3]).sum(2))
    keys=[l+'_'+r+'_'+opt+'_'+kind for kind in ('switch','excess')
          for opt in ('to_left','to_right') for l,r in PAIRS]
    d=intervals(dict(zip(keys,draws[0],strict=True)),dict(zip(keys,draws[1:].T,strict=True)),keys)
    both={}
    for l,r in PAIRS:
        k=l+'_'+r
        both[k]=all(d['items'][k+'_'+o+'_excess']['direction']=='positive' for o in ('to_left','to_right'))
    for item in d['items'].values():
        item['wins_per_window']=item.pop('pp')
    return dict(**d,both=both,seed=SEED,reps=reps,slots=unique,trials=slots.size,
                tasks=TASKS,ages=FIRST+LAST,pairs=PAIRS,labels=LABELS,
                columns=['trials','slots','left_only','right_only'],by_task=table.tolist())


if __name__=='__main__':
    import torch
    from nine_data import collect,digest
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    ref=Path(__file__).resolve().with_name('nineLong97.json')
    original=json.loads(ref.read_bytes())
    y,i,check=collect(Path(sys.argv[1]),FIRST+LAST)
    assert all(json.loads(json.dumps(v))==original[k] for k,v in check.items())
    assert original['methods']==list(METHODS) and original['scaled'] is False
    np.testing.assert_array_equal((y==0).sum((0,2)),original['counts'][0])
    result=analyze(y,i)
    assert result['trials']==N and result['slots']==37530
    print(json.dumps(dict(**result,source=digest(ref)),ensure_ascii=False,indent=2,allow_nan=False))

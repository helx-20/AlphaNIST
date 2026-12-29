"""Reallocate a fixed volume of training data using mutually exclusive failure categories."""
import hashlib,json,sys
from pathlib import Path
import torch
import numpy as np
from dense_bag import tally
from dense_exposure import digest,PARENT,BANK,HISTORY
from dense_bag import signature,probability
from early_visit import COPY_SHA,CELL_SHA

OLD='66af579331fe58d313fe3f46359b2b975b609f6a898fabc1222b4dde7ee259e4'


def fingerprint(seq):
    h=hashlib.sha256()
    for v in seq:
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def collect(x,k):
    record=Path(f'reachgrowplain{k}.json')
    assert digest(record)==HISTORY[k]
    r=json.loads(record.read_bytes())
    assert r['bank']==BANK
    v=0
    for s,h in zip(r['seeds'],r['records'],strict=True):
        q=x/r['job']/f'control-{s}.pt'
        assert hashlib.sha256(q.read_bytes()).hexdigest()==h
        a=torch.load(q,weights_only=True,map_location='cpu')['slots']
        assert list(a['fields'])==['steps','completed','failed','safety','contact','contact_on_first','contact_in_five','failed_in_five']
        z=a['counts'].numpy()
        assert z.shape==(3,262144,8) and not z[[0,2]].any() and z.min()>=0
        assert signature(a['cells'].numpy())==CELL_SHA
        v=v+z[1].astype(np.int64)
        cells=a['cells'].numpy()
    return r,cells,v


def labels(z):
    n,f,h,c,first,early,short=z[:,1:8].T
    counts=np.stack((first,early-first,c-early,h-c,f-h),1)
    assert np.all(n>=f) and counts.min()>=0 and (n>=0).all()
    assert np.all((short-early>=0)&(short-early<=h-c))
    assert np.array_equal(counts.sum(1),f)
    return counts


def allocation(task,history,multipliers):
    counts=labels(history)
    n,f=history[:,1:3].T
    weights=np.asarray(multipliers,dtype=np.int64)
    assert weights.shape==(5,) and weights.min()>0
    # Integer numerator until division, preserving ties in the original ranking.
    score=((counts@weights)*(n-f))/np.maximum(1,n*(n-1))
    y=np.ones_like(n)
    for t in range(5):
        ids=np.flatnonzero(task==t)
        assert score[ids].sum()>0
        ideal=len(ids)*score[ids]/score[ids].sum()
        floor=np.floor(ideal).astype(np.int64)
        extra=int(len(ids)-floor.sum())
        assert 0<=extra<len(ids)
        y[ids]+=floor
        y[ids[np.argsort(-(ideal-floor),kind='stable')[:extra]]]+=1
    assert (y[score==0]==1).all()
    return y


def build(root):
    origin=Path('reachgrowplain84.json')
    path=Path('dense97mildbag.json')
    cert=Path(__file__).with_name('FORCE_DATA_CN.md')
    assert digest(origin)==HISTORY[84] and digest(path)==OLD
    prev=json.loads(path.read_bytes())
    stage=json.loads(origin.read_bytes())
    old,t,x=collect(root,80)
    now,c,z=collect(root,84)
    assert np.array_equal(t,c) and now['previous']==old['actor']
    task=t%5
    h=x+z
    labels(x)
    labels(z)
    m=tally(task,h[:,1],h[:,2],1)
    assert np.array_equal(m,allocation(task,h,[1]*5))
    y=allocation(task,h,[3,3,3,1,1])
    assert signature(m)==COPY_SHA==prev['array'] and np.array_equal(m,prev['copies'])
    assert labels(h).sum(0).tolist()==[38519,75351,406415,413762,45568]
    assert prev['actor']==stage['actor']==PARENT and prev['bank']==stage['bank']==BANK
    assert prev['cells']==CELL_SHA and prev['extra']==1 and prev['tag']=='mildbag'
    assert prev['origin_table']==stage['table']
    file=root/stage['job']/'risk-128000.pt'
    assert digest(file)==stage['risk']
    risk=torch.load(file,weights_only=True,map_location='cpu')['scores']
    assert fingerprint([risk])==stage['scores']==prev['scores']
    def signs(v):
        p,q=[torch.from_numpy(t) for t in probability(task,risk.numpy(),v)]
        assert float((p/q).max())*4/3<2.8
        return fingerprint([p,q]),fingerprint([(p/q).float()])
    assert signs(m)==(prev['table'],prev['ratio'])
    table,ratio=signs(y)
    assert table!=prev['table'] and ratio!=prev['ratio']
    assert y.sum()==m.sum()==524288 and np.all(y>=1)
    for t in range(5):
        keep=task==t
        assert y[keep].sum()==m[keep].sum()==2*keep.sum()
    return dict(prev,tag='forcebag',array=signature(y),copies=y.tolist(),
                table=table,ratio=ratio,certificate=digest(cert))


if __name__=='__main__':
    torch.set_num_threads(2)
    d=build(Path(sys.argv[1])/'target20'/'search')
    print(json.dumps(d,allow_nan=False,separators=(',',':'),sort_keys=True))

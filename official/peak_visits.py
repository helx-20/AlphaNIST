"""Only the first original visit per lane group and slot, with a common 350-action follow-up."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch

SOURCE='5980b688f97c16441f815cf703fb7f7098c33e6848f1f44ed357dc98f629a1ce'
AUDIT='7414c691cba743ea7fee29954891b87016472fa94b7bdf3dbb0d67e6a62d5c54'
PARENT='432e78b55fa1f98ca400d163e415b7fe615480c8cdd3943e0e5dec9771fd8914'
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
K=262144
WIDTH=4096
H=128000
STOP=H-350


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def first_visit(reset,marks,loss,k=K,width=WIDTH,ticks=H):
    key,slot=reset.T
    assert np.array_equal(key[:width],np.arange(width)) and np.all(key[1:]>key[:-1])
    assert np.all((slot>=0)&(slot<k)) and np.all((key>=0)&(key<(ticks+1)*width))
    assert len(marks)==len(reset)-width and np.all(marks[:,1]>=0)
    first=np.full(k,len(key),np.int64)
    np.minimum.at(first,slot,np.arange(len(slot)))
    exist=first<len(key)
    idx=first[exist]
    assert (marks[idx[idx>=width]-width,1]==0).all()
    assert np.array_equal(slot[idx],np.where(exist)[0])
    start=np.full(k,-1,np.int32)
    start[exist]=key[idx]//width
    mature=exist&(start<=ticks-350)
    x=loss[:,:4].astype(np.int64)
    assert np.array_equal(loss[:,:4],x)
    end,root,s,safety=x.T
    assert np.isin(safety,[0,1]).all() and len(np.unique(root))==len(root)
    assert np.all((end>=root)&(end<width*ticks)&(end%width==root%width))
    length=(end-root)//width+1
    assert length.max()<=350
    j=np.searchsorted(key,root)
    assert np.array_equal(key[j],root) and np.array_equal(slot[j],s)
    take=(first[s]==j)&mature[s]
    assert np.all(length[take&(safety==0)]==350)
    code=np.where(mature,0,-1).astype(np.int8)
    code[s[take]]=(2-safety[take]).astype(np.int8)
    assert int((code>0).sum())==int(take.sum())
    lane=key%width
    order=np.argsort(lane,kind='stable')
    orig,nxt=order[:-1],order[1:]
    same=lane[orig]==lane[nxt]
    steps=np.full(len(key),-1,np.int32)
    steps[orig[same]]=(key[nxt[same]]-key[orig[same]])//width
    assert np.all((steps[orig[same]]>0)&(steps[orig[same]]<=350))
    assert (steps<0).sum()==width and np.array_equal(steps[j],length)
    span=np.full(k,-1,np.int16)
    span[mature]=steps[first[mature]]
    assert np.all((span[mature]>0)&(span[mature]<=350))
    return start,code,span


def inputs(folder):
    f=folder/'road117stepwise104.json'
    assert digest(f)==SOURCE
    d=json.loads(f.read_bytes())
    assert d['dataset']=='stepwise' and d['age']==104000 and d['seeds']==[88,89]
    tag=d['job']
    f=folder/(tag+'.json')
    assert digest(f)==AUDIT==d['audit']
    meta=json.loads(f.read_bytes())
    assert meta['bank']==d['bank']==BANK and meta['start']==meta['parent']==d['previous']==PARENT
    assert meta['stem']==tag and meta['solver_faults']==0 and meta['ticks']==H
    assert meta['total']['steps']==2*WIDTH*H and meta['entropy_on']==4000
    assert [r['record'] for r in meta['ranks']]==d['records']
    return meta


def rank(path,r,seed):
    assert r['seed']==seed
    def read(name,h):
        p=path/f'{name}-{seed}.pt'
        assert digest(p)==r[h]
        return torch.load(p,weights_only=True,map_location='cpu',mmap=True)
    v=read('control','record')
    q=read('pool','tape')
    z=read('coverage-control','coverage')
    assert q['bank']==v['bank']==BANK and v['seed']==q['seed']==seed
    assert z['ticks']==v['ticks']==H and z['n']==WIDTH and z['loss']
    assert list(z['fields'])[:4]==['index','root','slot','safety']
    assert list(v['slots']['fields'])[:4]==['steps','completed','failed','safety']
    data=v['draw_summary']['resets'].numpy()
    assert len(data)==r['completed']+WIDTH
    loss=z['rows'].numpy()
    assert len(loss)==r['raw_failures']==r['unique_failed_starts']
    totals=v['slots']['counts'][1].numpy()
    assert np.array_equal(totals[:,2],np.bincount(loss[:,2].astype(int),minlength=K))
    assert np.array_equal(totals[:,3],np.bincount(loss[:,2].astype(int),weights=loss[:,3],minlength=K))
    tick,code,span=first_visit(data,q['recovery']['rows'].numpy(),loss)
    return v['slots']['cells'].numpy(),tick,code,span


def collect(root,folder):
    meta=inputs(folder)
    v=[rank(root/'target20'/'search'/meta['stem'],r,s)
       for r,s in zip(meta['ranks'],[88,89],strict=True)]
    assert np.array_equal(v[0][0],v[1][0])
    return dict(cells=v[0][0],tick=np.stack([t for _,t,c,d in v]),code=np.stack([c for _,t,c,d in v]),
                length=np.stack([d for _,t,c,d in v]),
                source=np.array(SOURCE),raw=np.array(AUDIT))


if __name__=='__main__':
    torch.set_num_threads(1)
    dest=Path(sys.argv[2])
    assert dest.name=='visits125span.npz'
    a=collect(Path(sys.argv[1]),Path.cwd())
    if dest.exists():
        with np.load(dest,allow_pickle=False) as f:
            assert set(f.files)==set(a) and all(np.array_equal(f[k],x) for k,x in a.items())
    else:
        with dest.open('xb') as f:
            np.savez_compressed(f,**a)
    print(digest(dest))

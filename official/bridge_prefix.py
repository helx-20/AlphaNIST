"""Audit the observed pre-action score prefix without presuming a matched physics trajectory."""
import json,sys
from pathlib import Path

import numpy as np
from bridge_rules import TEST,CONFIRM,location,digest,source,ORIGINAL,RISK,STAGE
from bridge_read import load_verified
from bridge_gate import paired
from bridge_note import check,CARDS
from bridge_stats import reach,matrix


def start(x):return np.r_[0,x.cumsum(dtype=np.int64)[:-1]]


def first(length,scores,threshold):
    assert length.ndim==1 and length.dtype.kind in 'iu' and 0<length.min() and length.max()<=375
    assert scores.ndim==1 and length.sum()==len(scores) and np.isfinite(scores).all()
    starts=start(length)
    pick=scores>threshold
    ids=np.arange(len(scores))
    j=np.minimum.reduceat(np.where(pick,ids,len(scores)),starts)
    at=np.where(j==len(scores),0,j-starts+1)
    assert np.array_equal(at>0,np.maximum.reduceat(scores,starts)>threshold)
    assert (at<=length).all() and (at>=0).all()
    return at


def audit(n,x,m,y,threshold):
    assert len(n)==len(m)>0 and x.dtype==y.dtype==np.float32
    a=first(n,x,threshold)
    b=first(m,y,threshold)
    prefix=np.minimum(np.where(a,a,n),np.where(b,b,m))
    ix=np.arange(prefix.sum())-np.repeat(start(prefix),prefix)
    left=x[ix+np.repeat(start(n),prefix)]
    right=y[ix+np.repeat(start(m),prefix)]
    delta=np.abs(left-right)
    peak=np.maximum.reduceat(delta,start(prefix))
    drift=left.view(np.uint32)!=right.view(np.uint32)
    gap=np.minimum.reduceat(np.where(drift,ix+1,999),start(prefix))
    same=(gap==999)
    assert not (same&(peak!=0)).any()
    aligned=(a==b)&((a>0)|(n==m))
    earlier_end=((a==0)&(n<b))|((b==0)&(m<a))
    assert not ((a!=b)&same&~earlier_end).any()
    return dict(old=a,new=b,gap=np.where(same,0,gap),peak=peak,prefix=prefix,
                matched=aligned&same,aligned=aligned)


def counts(before,after,info):
    old,new=info['old'],info['new']
    cell=2*(old>0)+(new>0)
    stable=info['matched']
    r=reach(before,after,old>0,new>0)
    key=4*cell+2*info['aligned']+((info['gap']==0)*1)
    detail={}
    for j in range(4):
        rows=[]
        for k in range(4):
            keep=key==j*4+k
            gaps=info['gap'][keep]
            peak=info['peak'][keep]
            rows.append(dict(n=int(keep.sum()),cross=matrix(before[keep],after[keep]),
                             starts=int((gaps==1).sum()),changed=int((gaps>0).sum()),
                             large=int((peak>1e-6).sum())))
        assert np.array_equal(np.sum([x['cross'] for x in rows],axis=0),r['cross'][j])
        detail[str(j)]=rows
    assert sum(detail[str(j)][3]['n'] for j in (0,3))==int(stable.sum())
    return dict(summary=r,by_prefix=detail)


def compare(root,d,part,seeds,cards):
    paths=[]
    for seed,card in zip(seeds,cards,strict=True):
        pair=[]
        for code in ('old','high'):
            name=d['name'] if code=='high' else 'base'
            r=load_verified(root,name,code,seed,card)
            assert r[0]==d['records'][part][code][len(paths)]
            f=location(root,name,code,seed,card)/'trials.json'
            length=np.concatenate([t['length'] for t in json.loads(f.read_bytes())['trials']])
            assert length.shape==(20480,)
            pair.append((r,length))
        (left,n),(right,m)=pair
        paired(left,right)
        match=audit(n,left[1]['scores'],m,right[1]['scores'],d['level'])
        assert np.array_equal(match['new']>0,right[1]['new']>0)
        paths.append(dict(**match,before=left[1]['y'],after=right[1]['y']))
    full={k:np.concatenate([p[k] for p in paths]) for k in paths[0]}
    q=counts(full.pop('before'),full.pop('after'),full)
    assert q['summary']==d['reach'][part]
    return q


def one(root,folder,name):
    f=folder/f'bridge{name}.json'
    d=json.loads(f.read_bytes())
    check(d,name[:4],int(name[4:]))
    assert d['model']==source(root,name)['sha'] and d['old']==ORIGINAL and d['risk']==RISK
    assert digest(root/STAGE/f'lock-{name}.json')==d['lock']
    return dict(name=name,sha=digest(f),level=d['level'],test=compare(root,d,'test',TEST,CARDS[2:]),
                confirm=compare(root,d,'confirm',CONFIRM,CARDS[:2]))


if __name__=='__main__':
    assert len(sys.argv)>3 and len(set(sys.argv[3:]))==len(sys.argv)-3
    print(json.dumps({n:one(Path(sys.argv[1]),Path(sys.argv[2]),n) for n in sys.argv[3:]},
                     sort_keys=True,allow_nan=False))

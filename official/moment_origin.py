"""Attribute paired changes in duration and centered moments to pre-reset tags, not outcomes."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from moment_replay import law_and_features,check,BANK,sha,read_all,SOURCES,HASHES,propose
from moment_stats import pack,components
from moment_law import inventory,NAMES

PROOF='667657d5f1db212be087198333364f7aab87d9c162d4149e44e7d62e781da927'
TAGS=('start_random','start_assembled','start_near_assembled','start_pick',
      'grasped_near_goal','start_grasped','start_near_grasped')


def split(z,x,tag,mask,nt=7):
    assert tag.shape==mask.shape==(len(x),)
    assert tag.min()>=0 and tag.max()<nt
    slot=z['slot']
    assert mask.dtype==bool
    vec,_=components(z,x)
    n=len(slot)
    totals=vec.mean(0)
    den=totals[0,0]*totals[0,1:]
    assert np.all(den>0)
    ov=(totals[0]+totals[3])*.5
    def group(where):
        rows=where[slot]
        part=vec[rows]
        mu=part.sum(0)/n
        d=mu[3]-mu[0]
        term=np.stack([d[0]*ov[1:],d[1:]*ov[0]])/den
        h=z['steps'][rows]
        hist=np.histogram(h,[1,2,6,9,33,129,351])[0]
        assert hist.sum()==len(h)
        return dict(slots=int(where.sum()),draws=len(h),steps=int(h.sum()),length=hist.tolist(),
                    unique=int(len(np.unique(slot[rows]))),targets=x[where].sum(0).tolist(),
                    factors=mu.tolist(),cost=float(d[0]),budget=term.tolist())
    def sumcheck(bins,g):
        for k in ('slots','draws','steps','length','unique','targets','factors','cost','budget'):
            np.testing.assert_allclose(np.sum([r[k] for r in bins],axis=0),g[k],rtol=1.e-10,atol=1.e-11)
    a=group(np.ones(len(tag),dtype=bool))
    b=group(mask)
    by=[group(tag==i) for i in range(nt)]
    low=[group(mask&(tag==i)) for i in range(nt)]
    sumcheck(by,a)
    sumcheck(low,b)
    np.testing.assert_allclose(np.sum(a['budget'],axis=0),
                               totals[3,0]*totals[3,1:]/den-1.,rtol=1.e-10,atol=1.e-11)
    return dict(total=a,low=b,tag=by,low_by_tag=low)


def review(jobs,root,work):
    path=work/'moment76review.json'
    assert sha(path)==PROOF
    d=json.loads(path.read_bytes())
    assert d['mode']=='review'
    material,seen,law,p,q=law_and_features(root,work)
    bank=check(root,BANK)
    assert tuple(bank['info']['tags'])==TAGS
    tag=bank['cells'].numpy()//5
    res={}
    starts=set()
    for i,key in enumerate(('fit','review')):
        old=d['data'][key]
        path=work/old['file']
        assert sha(path)==old['sha']==HASHES[i]
        obj=json.loads(path.read_bytes())
        z=read_all(jobs,obj,SOURCES[i],material,seen,law,starts)
        if not i:
            bins,x,model=propose(q,z['slot'],z['steps'],z['values'][:,0])
            assert model==d['model'] and inventory(x,p,law[2])==d['inventory']
        np.testing.assert_array_equal(pack(z,x,288),old['totals'])
        r=split(z,x,tag,bins==0)
        for k in ('total','low'):
            b=r[k]
            if k=='low':
                assert b['slots']==d['model']['bins'][0]['size']
                ref=old['influence']['bins'][0]
                np.testing.assert_allclose(b['factors'][3],
                                            [s['sum']/old['n'] for s in ref['fitted']],rtol=1.e-10)
            else:
                ref=old
            assert b['draws']==ref['n'] and b['unique']==(old['distinct'] if k=='total' else ref['unique'])
        res[key]=r
    return dict(proof=PROOF,tags=TAGS,names=NAMES,bank=BANK,edges=[1,2,6,9,33,129,351],data=res)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(review(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))

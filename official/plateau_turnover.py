"""Evaluate change from the common 84k parent. No use of evaluation slot IDs in training."""
from hashlib import sha256
import json,sys
from pathlib import Path
from importlib import import_module
import numpy as np
from probe_stats import intervals


def classify(base,slots):
    """An initial slot may occur multiple times, with multiple actions and outcomes."""
    assert base.dtype==np.bool_ and base.ndim==3 and slots.shape==base.shape and slots.dtype.kind in 'iu'
    raw=np.empty(base.shape,np.int8)
    weight=np.zeros((*base.shape,3))
    for i in range(len(base)):
        for j in range(base.shape[1]):
            x=base[i,j]
            _,inv,count=np.unique(slots[i,j],return_inverse=True,return_counts=True)
            bad=np.bincount(inv,weights=x)
            other=count[inv]-1
            peer=(bad[inv]-x)/np.maximum(1,other)
            weight[i,j]=np.stack([peer,(other>0)-peer,other==0],axis=-1)
            raw[i,j]=np.select((x,bad[inv]>0,count[inv]>1),(0,1,2),3)
    assert np.array_equal(raw==0,base)
    assert (weight>=0).all() and (weight.sum(-1)==1).all()
    return raw,weight


def categories(base,slots):
    return classify(base,slots)[0]


def rows(base,slots,failed,codes,ages,replay,reps=5000):
    assert failed.dtype==np.bool_ and failed.shape==base.shape+(len(codes),len(ages))
    assert len(codes)==len(set(codes)) and len(ages)==len(set(ages))
    group,weight=classify(base,slots)
    nf=np.array([(group==k).sum((0,2)) for k in range(4)])
    assert np.array_equal(nf[0],base.sum((0,2))) and nf.sum()==base.size
    difference=base[...,None,None].astype(np.int8)-failed
    results={}
    point={}
    boot={}
    m=replay(difference.reshape(*base.shape,-1),slots,reps)
    assert m.shape==(base.shape[1],reps,len(codes)*len(ages))
    draws=m.mean(0).reshape(reps,len(codes),len(ages))
    net=difference.mean((0,1,2))*100
    for j,c in enumerate(codes):
        point[c]=net[j].mean()
        boot[c]=draws[:,j].mean(1)
        # Relative to the test parent, use the same trial and also check all its slot peers.
        result=[]
        for k,a in enumerate(ages):
            f=failed[...,j,k]
            now=np.stack([((group==t)&f).sum((0,2)) for t in range(4)])
            fix=nf[0]-now[0]
            change=fix-now[1:].sum(0)
            assert (now<=nf).all() and now.sum()==f.sum()
            assert np.array_equal(change,difference[...,j,k].sum((0,2)))
            peer=np.stack([(weight*mask[...,None]).sum((0,1,2))
                           for mask in (base&~f,~base&f)])
            np.testing.assert_allclose(peer.sum(1),[fix.sum(),now[1:].sum()],atol=1e-8)
            result.append(dict(age=int(a),failed_by_initial=now.tolist(),recovered=fix.tolist(),
                               net=change.tolist(),peer_saved_lost=peer.tolist()))
        results[c]=result
    return dict(peer_count=weight.sum((0,1,2)).tolist(),peer_base=(weight*base[...,None]).sum((0,1,2)).tolist(),
                initial=nf.tolist(),groups=results,trial_count=base.size,estimates=intervals(point,boot,tuple(point)))


def collect(root,family):
    assert family in ('dense','return','packet')
    base=where=None
    api=import_module(family+'_compare')
    panel=import_module(family+'_panel')
    n=[];sources={}
    for age in api.AGES:
        point,b,s=panel.collect(root,age)
        p=Path(f'{family}Point{age}.json')
        q=p.read_bytes()
        assert json.loads(q)==json.loads(json.dumps(point,allow_nan=False)) and q==(panel.native.HERE/p.name).read_bytes()
        sources[p.name]=sha256(q).hexdigest()
        if base is None:
            base=~b['start']['clean']
            where=s
        np.testing.assert_array_equal(~b['start']['clean'],base)
        np.testing.assert_array_equal(s,where)
        assert base.sum()==1022 and point['slots']==37530 and point['trials']==base.size==102400
        n.append(np.stack([~b[c]['clean'] for c in api.CODES],axis=-1))
    failed=np.stack(n,axis=-1)
    result=rows(base,where,failed,api.CODES,api.AGES,api.draw_by_task)
    cmp=Path(f'{family}Full{api.AGES[-1]}.json')
    q=cmp.read_bytes()
    original=json.loads(q)
    assert original['inputs']==sources and q==(panel.native.HERE/cmp.name).read_bytes()
    assert original['groups']==[[c,a] for c in api.CODES for a in api.AGES]
    original_failures=np.array(original['counts'])[1:].sum(0)
    np.testing.assert_array_equal(failed.sum((0,2)).reshape(5,-1),original_failures)
    return dict(**result,slots=37530,seed=api.SEED,draws=5000,sources=sources,
                family=family,summary=sha256(q).hexdigest(),codes=list(api.CODES),ages=list(api.AGES))


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(collect(Path(sys.argv[1]),sys.argv[2]),allow_nan=False,indent=2))

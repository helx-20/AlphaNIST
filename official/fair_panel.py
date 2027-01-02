"""Compare the official continuation and the earlier high scorer at matched test multipliers."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from fair_scale import (GROUPS,SCALES,CASES,name,prior,metadata,endpoint,make,checkpoint,load,
                        digest,BANKS,SEEDS,KEY,ORIGINAL,RECORD,HERE)
import quiet_scale,fine_scale,forty_panel
from native_panel import (STAMP,TASKS,audit,check_slots,summarize,classes,five_log,lanes,
                          draw_by_task,intervals,verify,released)
from summit_source import key as summit_key
SEED=138277


def rules(groups):
    assert groups in (GROUPS[:2],GROUPS)
    same=[('w113','p113')]
    if len(groups)==3:
        same.extend([('p120','p113'),('w113','p120')])
    pairs={}
    for a,b in same:
        for p in SCALES:
            pairs[a+'_'+b+'_'+p]=(name(a,p),name(b,p))
    for a in groups:
        for i,j in ('hn','fn','fh'):
            pairs[a+'_'+i+j]=(name(a,i),name(a,j))
    gaps={}
    for a,b in same[:2]:
        for p in 'hf':
            k=a+'_'+b+'_'
            gaps[k+p+'n']=(k+p,k+'n')
    assert (len(pairs),len(gaps))==((9,2) if len(groups)==2 else (18,4))
    return pairs,gaps


def analyze(ys,slots,groups,reps=5000):
    pairs,gaps=rules(groups)
    assert slots.shape==(5,5,4096)
    assert set(ys)=={name(v,p) for v in groups for p in SCALES}
    assert all(u.shape==slots.shape and np.isin(u,range(4)).all() for u in ys.values())
    counts={k:np.bincount(x.ravel(),minlength=4).tolist() for k,x in ys.items()}
    details={}
    diffs={}
    for k,(a,b) in pairs.items():
        details[k]=summarize(ys[b],ys[a])
        diffs[k]=(ys[a]==0).astype(np.int8)-(ys[b]==0)
        assert counts[a][0]-counts[b][0]==details[k]['change'][0]==int(diffs[k].sum())
    mat=np.stack(list(diffs.values()),-1)
    vals=dict(zip(diffs,mat.mean((0,1,2))*100,strict=True))
    sims=dict(zip(diffs,draw_by_task(mat,slots,reps,SEED).mean(0).T,strict=True))
    for k,(a,b) in gaps.items():
        vals[k]=vals[a]-vals[b]
        sims[k]=sims[a]-sims[b]
    return dict(counts=counts,detail=details,pairs=pairs,gaps=gaps,seed=SEED,draws=reps,
                **intervals(vals,sims,list(vals)))


def originals(root,groups):
    ref=HERE/'bendPoint113.json'
    assert digest(ref)==RECORD
    record=released(ref)
    tag=verify(record)
    path,training=checkpoint(root,'w113')
    assert record['training'][KEY]==training and training['sha']==ORIGINAL
    out={KEY:(path,ORIGINAL,training['log'],record,digest(ref))}
    for mod,model,doc,sha in ((quiet_scale,'quietfive113','quietCheck136.json',
                             '7278f56eafbc6d8ca375111cd40a1ab718e3bfbfbc0090688ea6f9e0c530dbc9'),
                            (fine_scale,'finefour113','fineCheck139.json',forty_panel.ORIGIN)):
        f=HERE/doc
        assert digest(f)==sha
        h=released(f)
        assert verify(h)==tag
        meta=mod.metadata(model)
        data=released(meta)
        assert data==mod.make(root,model) and digest(meta)==h['evidence'][model]
        out[model]=(mod.endpoint(root,model),data['sha'],digest(meta),h,sha)
    for v in groups[1:]:
        a=int(v[1:])
        m=summit_key(97,a)
        path,rec=checkpoint(root,v)
        doc=HERE/f'summit138At{a}.json'
        h=released(doc)
        assert h['training'][m]==rec and h['at']==a*1000
        assert verify(h)==tag
        out[m]=(path,rec['sha'],rec['log'],h,digest(doc))
    return out


def panel(root,cut):
    groups=GROUPS[:2] if cut==113 else GROUPS
    assert cut in (113,120)
    src=originals(root,groups)
    names=[name(v,p) for v in groups for p in SCALES]
    evidence={}
    for k in names:
        z=make(root,k)
        f=metadata(k)
        assert z==released(f) and z['device']==1 and z['n']==9600 and z['before']['mean']==z['after']['mean']
        p=endpoint(root,k)
        evidence[k]=dict(file=digest(f),sha=z['sha'],source=z['source'],requests=z['requests'],
                         sigma=z['sigma'],changed=z['changed'])
        src[k]=(p,z['sha'],digest(f),None,None)
        for old in {prior(k,j) for j in range(5)}-{None}:
            # Existing results are reused only after comparing all policy tensors.
            a=load(src[old][0])['actor_state_dict']
            b=load(p)['actor_state_dict']
            assert set(a)==set(b)
            assert all(a[i].dtype==b[i].dtype and torch.equal(a[i],b[i]) for i in a)
    rows=[]
    indexes=[]
    ys={k:np.empty((5,5,4096),np.int8) for k in names}
    used=0
    for j,seed in enumerate(SEEDS):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==BANKS[seed]
        alias={k:(prior(k,j) or k) for k in names}
        assert len(set(alias.values()))==len(names)
        paths={m:(m,src[m][0]) for m in alias.values()}
        rec,raw,index=audit(folder,seed,paths)
        logs={}
        for k,m in alias.items():
            path,sha,h,old,ref=src[m]
            z=rec['models'][m]
            assert z['sha']==sha
            logs[m]=five_log('original',m,seed,z,path,h,folder)
            assert logs[m]['gpu']==1
            if m!=k:
                used+=1
                assert seed not in evidence[k]['requests'] and old is not None
                prev=old['records'][j]
                assert prev['seed']==seed and z==prev['models'][m] and logs[m]==prev['logs'][m]
            else:
                assert seed in evidence[k]['requests'] and old is None
            f=folder/(m+'.json')
            lanes(f,z,raw[m])
            trials=json.loads(f.read_bytes())['trials']
            assert len(trials)==8
            assert all(t['seed']==seed+q and t['factor']==.9 and not t['excluded'] and
                       t['initial']==rec['initial'][q] and t['lane']==list(range(2560))
                       for q,t in enumerate(trials))
            sig=[(t['slots'],t['task'],t['flags']) for t in trials]
            if k==names[0]:reference=sig
            assert sig==reference
            y=np.array([t['outcome'] for t in trials])
            assert y.shape==(8,2560,5)
            ys[k][j]=classes(y.reshape(-1,5)).reshape(8,5,512).transpose(1,0,2).reshape(5,4096)
        rows.append(dict(**rec,alias=alias,logs=logs))
        indexes.append(index)
    from hashlib import sha256
    manifest=[{k:r[k] for k in ('seed','bank','initial','slots')} for r in rows]
    assert sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()==STAMP
    slots=np.stack(indexes)
    check_slots(slots)
    assert used==(8 if cut==113 else 10) and all(len(np.unique(x))>0 for x in slots)
    data=dict(machine='original',cut=cut,task_order=list(TASKS),order=names,slots=37530,trials=int(slots.size),
              manifest=STAMP,rows=rows,existing=used,added=len(names)*5-used,metadata=evidence,
              reference={k:r[-1] for k,r in src.items() if r[-1]})
    return dict(**data,**analyze(ys,slots,groups))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(panel(Path(sys.argv[1]),int(sys.argv[2])),indent=1,allow_nan=False))

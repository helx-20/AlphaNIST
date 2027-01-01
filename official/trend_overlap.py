"""Paired residual failures. Use already evaluated trials. Never route their IDs to training."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from clean_pair import classes

AGES=(113,114,115,116)
SEEDS=(8741,2454000,2454100,2454200,2454300)
NAMES=('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')
FIELDS=('seed','factor','initial','names','excluded','flags','task','lane','slots','start_xy_z_tilt','tag')
HERE=Path(__file__).resolve().parent


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def profile(mat,slot):
    """Rows share the exact trial key across columns. Each slot denotes a cluster of rows."""
    assert mat.ndim==2 and mat.shape[0]==len(slot) and mat.shape[1]==4
    assert mat.dtype.kind in 'iu' and np.isin(mat,np.arange(4)).all()
    _,idx,n=np.unique(slot,return_inverse=True,return_counts=True)
    idx=idx.reshape(-1)
    failures=mat!=0
    repeats=np.bincount(failures.sum(1),minlength=5)
    assert np.arange(5)@repeats==failures.sum()
    causes=np.stack([np.bincount(m,minlength=4) for m in mat.T])
    hist=np.zeros((len(n),4),int)
    np.add.at(hist,idx,failures.astype(int))
    probs=hist/n[:,None]
    # Null: permute the four checkpoints independently within every repeated start.
    expect=np.zeros((len(n),5))
    expect[:,0]=1.
    for p in probs.T:
        expect=expect*(1-p[:,None])+np.roll(expect,1,axis=1)*p[:,None]
    assert np.allclose(expect.sum(1),1.) and np.isclose(n@expect@np.arange(5),failures.sum())
    s=hist[:,0]
    keep=n>1
    n0=int(s[keep].sum())
    other=np.sum((s[keep,None]*hist[keep,1:]-np.stack([
        np.bincount(idx,weights=(failures[:,0]&failures[:,t]),minlength=len(n))[keep]
        for t in range(1,4)],axis=1))/(n[keep,None]-1),axis=0)
    same=(failures[keep[idx],0,None]&failures[keep[idx],1:]).sum(0)
    assert (same<=n0).all() and (other>=0).all() and (other<=n0+1.e-8).all()
    transition=np.stack([np.bincount(4*mat[:,0]+col,minlength=16).reshape(4,4) for col in mat.T[1:]])
    assert np.all(transition.sum(1)==causes[1:]) and np.all(transition.sum(2)==causes[0])
    stuck=failures.all(1)
    persist=np.bincount(mat[stuck,0],minlength=4)
    assert persist.sum()==repeats[4]
    return dict(trials=len(mat),slots=len(n),repeats=repeats.tolist(),shuffled=(n@expect).tolist(),
                causes=causes.tolist(),singleton=int((n==1).sum()),singleton_bad=int(s[~keep].sum()),
                opportunities=n0,same=same.tolist(),other=other.tolist(),transition=transition.tolist(),
                same_cause=int((stuck&(mat==mat[:,0,None]).all(1)).sum()),common_first=persist.tolist(),
                all_seen=int(n[(hist==n[:,None]).all(1)].sum()))


def one_task(folder,row,key,record):
    p=folder/(key+'.json')
    assert digest(p)==row['models'][key]['record']
    t=json.loads(p.read_bytes())['trials']
    assert len(t)==8 and all(len(w['outcome'])==2560 for w in t)
    assert all(w['sha']==row['models'][key]['sha'] for w in t)
    sig=sha256(json.dumps([[w[f] for f in FIELDS] for w in t],sort_keys=True).encode()).hexdigest()
    slot=np.asarray([w['slots'] for w in t]).reshape(8,5,512)
    assert slot.min()>=0 and slot.max()<8192
    ids=slot.transpose(1,0,2).reshape(5,4096)
    y=np.asarray([w['outcome'] for w in t])
    c=classes(y.reshape(-1,5)).reshape(8,5,512).transpose(1,0,2).reshape(5,4096)
    assert row['models'][key]['success']==int((c==0).sum())
    record.append(row['models'][key]['record'])
    return sig,ids,c


def combined(y,slots):
    assert y.shape==(5,5,4096,4) and slots.shape==y.shape[:-1]
    v=profile(y.reshape(-1,4),slots.ravel())
    assert v['slots']==37530 and v['singleton']==8383
    rows=[profile(y[:,j].reshape(-1,4),slots[:,j].ravel()) for j in range(5)]
    for k in v:
        np.testing.assert_allclose(np.sum([r[k] for r in rows],axis=0),v[k],atol=1.e-7)
    return dict(all=v,by_task=rows)


def report(root,where,points):
    t=where/'trend137.json'
    x=json.loads(t.read_bytes())
    labels=['quietfive113','trendfive114','trendfive115','trendfive116']
    assert x['order']==labels and x['seed']==137001 and x['ages']==[a*1000 for a in AGES]
    meta={t.name:digest(t)}
    rows=[(x,n,.5) for n in labels]
    if points:
        for a in AGES:
            p=where/f'bendPoint{a}.json'
            b=json.loads(p.read_bytes())
            assert b['at']==a*1000 and b['scale']==1.
            meta[p.name]=digest(p)
            rows.append((b,'b116bendw'+str(a),1.))
    slots,sigs,files=[],[],{}
    out=[]
    for i,(d,n,r) in enumerate(rows):
        assert tuple(d['tasks'])==NAMES and d['trials']==102400 and d['slots']==37530
        if i<4:
            assert r==d['scale'][n]==.5
        files[n]=[]
        cells=[]
        for j,seed in enumerate(SEEDS):
            row=d['records'][j]
            assert row['seed']==seed and row['logs'][n]['gpu']==[0,0,1,0,1][j]
            g,s,y=one_task(root/'fiveBanks'/str(seed),row,n,files[n])
            s=s+8192*(5*j+np.arange(5)[:,None])
            if not i:
                slots.append(s)
                sigs.append(g)
            assert sigs[j]==g and np.array_equal(slots[j],s)
            cells.append(y)
        z=np.stack(cells)
        assert int((z==0).sum())==d['totals'][n]['success']
        assert (z==0).sum((0,2)).tolist()==d['totals'][n]['by_task']
        out.append(z)
    result=dict(inputs=meta,raw=files,ages=AGES,initial=sigs,tasks=NAMES)
    slots=np.stack(slots)
    y=np.stack(out,axis=3)
    result['half']=combined(y[...,:4],slots)
    if points:
        result['native']=combined(y[...,4:],slots)
        result['common_all']=int((y!=0).all(3).sum())
        result['changed']=[np.bincount((4*y[...,i+4]+y[...,i]).ravel(),minlength=16).reshape(4,4).tolist()
                           for i in range(4)]
    return result


if __name__=='__main__':
    assert sys.argv[2] in ('half','all')
    print(json.dumps(report(Path(sys.argv[1]),HERE,sys.argv[2]=='all'),allow_nan=False,indent=2))

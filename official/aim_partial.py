"""Descriptive closeout following the instruction to restrict changes to training data."""
from pathlib import Path
import sys,json
import numpy as np
import torch
import aim_panel as ap
from aim_panel import check_slots,indicators,pair,lanes,summary,audit,five_log,verify,digest,BANKS,STAMP,TASKS
import aim_noise_report as noise
import solo_source as solo

NAMES=dict(P='plain',E='baseredo',G='meanredo',I='aimzero',J='aimstep',K='rayzero',L='raystep',S='solostep')
SPAN={m:tuple(range(73,78 if m in 'IK' else 74 if m=='S' else 81)) for m in NAMES}
STAGES=['x74','b74','x76','b76','x78','x80']


def ref(k,a):
    assert a in SPAN[k]
    lib=solo if k=='S' else ap.origin(NAMES[k],a)
    return lib,lib.key(72 if a<=76 else 76,NAMES[k],a)


def same(a,b,names):
    for n in names:
        for k in ('training','totals'):
            assert a[k][n]==b[k][n]
        for x,y in zip(a['records'],b['records'],strict=True):
            assert all(x[k]==y[k] for k in ('seed','bank','slots','initial'))
            for k in ('models','logs'):
                assert x[k][n]==y[k][n]


def changes(y,z):
    # outcome 0 success, 1 safety failure, 2 pure timeout.
    assert y.shape==z.shape==(5,5,4096)
    transition=np.stack([np.bincount((3*r+t).ravel(),minlength=9).reshape(3,3)
                         for r,t in zip(z.transpose(1,0,2),y.transpose(1,0,2),strict=True)])
    delta=transition.sum(1)-transition.sum(2)
    assert not delta.sum(1).any()
    assert np.array_equal(delta[:,0],(y==0).sum((0,2))-(z==0).sum((0,2)))
    return dict(success_safety_timeout=delta.sum(0).tolist(),by_task=delta.tolist(),
                recovered=int(transition[:,1:,0].sum()),lost=int(transition[:,0,1:].sum()),
                transition=transition.tolist())


def read(root,a,files):
    assert 73<=a<=80
    labels={k:ref(k,a) for k in NAMES if a in SPAN[k]}
    paths={n:lib.source(root,n) for lib,n in labels.values()}
    train={n:v[1] for n,v in paths.items()}
    items={k:train[n] for k,(_,n) in labels.items()}
    assert len(set(v['sha'] for v in items.values()))==len(items)
    org=ap.originals(a)
    files[ap.old.reference(a).name]=digest(ap.old.reference(a))
    prev=ap.evidence(76) if a>76 else None
    if a<=77:
        ap.validate(a,{n:v for n,v in train.items() if n!=ref('S',73)[1]},prev)
    for k,v in items.items():
        steps=1000*(1+(a-73)%4)
        assert v['entropy_on']==steps and not v['entropy_off'] and v['age']==a*1000
        assert [j['at'] for j in v['changes']]==[t for t in (64000,128000) if t<=steps*32]
        assert [q[0] for q in v['first']]==[q[0] for q in items['P']['first']]
        if a>76:
            assert v['parent']==prev['totals'][ref(k,76)[1]]['sha']
        if k in 'IJKL':
            assert v['gate']==ap.GATE and v['limit']==40
            assert all(v[q]==items['E'][q] for q in ('fit','center','rule'))
    if 'S' in items:
        assert a==73 and items['S']['gate']==ap.GATE
        assert all(items['S'][q]==items['J'][q] for q in ('parent','receipt','initial','first'))
        ap.old.check_stream(items['S']['actions'])
    names=list(paths)
    records=[]
    entries={n:[] for n in names}
    slots=[]
    for i,(s,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert digest(folder/'bank.pt')==h
        rec,raw,ix=audit(folder,s,{n:(n,x[0]) for n,x in paths.items()})
        logs={}
        for lib,n in labels.values():
            row=rec['models'][n]
            assert row['sha']==train[n]['sha']
            log=logs[n]=five_log('original',n,s,row,paths[n][0],train[n]['log'],folder)
            assert log['gpu']==lib.device(n,s)==[0,0,1,0,1][i]
            entries[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs))
        slots.append(ix)
    panel=dict(order=names,manifest=STAMP,trials=102400,slots=37530,totals=summary(records,names),
               tasks=list(TASKS),records=records,training=train)
    verify(panel)
    same(panel,org,names[:3])
    if a<=77:
        prior=ap.evidence(a)
        files[ap.reference(a).name]=digest(ap.reference(a))
        same(panel,prior,prior['order'])
    values={}
    for k,(_,n) in labels.items():
        hits=indicators(*np.stack(entries[n],axis=1))
        x=hits['safety'].astype(np.int8)+2*hits['timeout'].astype(np.int8)
        assert np.array_equal(x==0,hits['clean'])
        for i,field in enumerate(('by_task','safety','timeout')):
            assert (x==i).sum((0,2)).tolist()==panel['totals'][n][field]
        values[k]=x
    panel['differences']={l+r:changes(values[l],values[r]) for l,r in
                         ['JP','JE','LP','LE','JI','LK','SP','JS'] if l in labels and r in labels}
    check_slots(np.stack(slots))
    return panel,np.stack(slots)


def effects(c):
    net0=c['jp']-c['pp']
    net1=c['jj']-c['pj']
    noise0=c['pj']-c['pp']
    noise1=c['jj']-c['jp']
    assert net0+noise1==net1+noise0==c['jj']-c['pp']
    return dict(total=c['jj']-c['pp'],model_at_P=net0,model_at_J=net1,
                scale_at_P=noise0,scale_at_J=noise1,average_model=(net0+net1)/2,
                average_scale=(noise0+noise1)/2,interaction=net1-net0)


def aggregate(root):
    files={}
    rows={}
    slots=None
    for a in ap.AGES:
        rows[a],index=read(root,a,files)
        if slots is None:
            slots=index
        np.testing.assert_array_equal(slots,index)
    assert sum(len(d['order']) for d in rows.values())==51
    y,idx,z=noise.pack(root,STAGES)
    np.testing.assert_array_equal(idx,slots)
    cells={}
    for key,(c,a) in zip(z['order'],z['cell_order'],strict=True):
        cells[c,a]=z['totals'][key]['success']
        if c[0]==c[1]:
            assert ref(c[0].upper(),a)[1]==key
            same(z,rows[a],[key])
    for stage in STAGES:
        f=Path('aimNoiseCheck93'+stage+'.json')
        files[f.name]=digest(f)
        assert digest(ap.HERE/f.name)==files[f.name]
        prev=json.loads(f.read_bytes())
        assert prev['stages']==[stage]
        for k in prev['order']:
            assert prev['totals'][k]==z['totals'][k]
            for r,b in zip(z['records'],prev['records'],strict=True):
                assert all(r[h][k]==b[h][k] for h in ('models','logs'))
    parts={a:effects({c:cells[c,a] for c in ('pp','jp','pj','jj')}) for a in (74,76,78,80)}
    return dict(files=files,arms=NAMES,span=SPAN,points=rows,scale=z,parts=parts,
                note='Interrupted, descriptive summaries only. No replacement for the 132 registered comparisons.')


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==3:
        t,_=read(root,int(sys.argv[2]),{})
        print(t['order'])
    else:
        print(json.dumps(aggregate(root),allow_nan=False,indent=2))

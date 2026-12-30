"""Paired 97–116k trajectory changes. Native windows and 0.6 endpoints remain separate."""
import json,sys
from pathlib import Path
import numpy as np
from seven_stats import draw_by_task
from probe_stats import intervals

NATIVE=tuple(range(97,117))
SCALE=(100,104,108,112,116)
CODES=('P','DR','A')
PAIRS=(('DR','P'),('A','P'),('A','DR'))


def windows(a,y,size):
    assert y.shape[-1]==len(a)==size*5
    return y.reshape((*y.shape[:-1],5,size)).mean(-1)


def slope(a,y):
    t=np.array(a,dtype=float)
    assert t.shape==(y.shape[-1],) and np.all(t[1:]>t[:-1])
    t-=t.mean()
    return np.sum(t*y,axis=-1)/float(t@t)


def contrast(x,scaled):
    # Last two dimensions are age and method. Values already represent percentages.
    a=SCALE if scaled else NATIVE
    n=1 if scaled else 4
    assert x.shape[-2:]==(len(a),3)
    columns={m:x[...,i] for i,m in enumerate(CODES)}
    out={}
    for m,v in columns.items():
        w=windows(a,v,n)
        out[m+'_gain']=w[...,-1]-w[...,0]
        out[m+'_recent']=w[...,-1]-w[...,-2]
        out[m+'_slope']=slope(a,v) if scaled else slope(a[n:],v[...,n:])
    for l,r in PAIRS:
        diff=columns[l]-columns[r]
        w=windows(a,diff,n)
        k=l+'_'+r
        out[k+'_all']=diff[...,n:].mean(-1)
        out[k+'_late']=w[...,-1]
        out[k+'_change']=w[...,-1]-w[...,0]
    assert len(out)==18
    return out


def analyze(y,slots,scaled,reps=5000):
    a=SCALE if scaled else NATIVE
    n=1 if scaled else 4
    seed=1171166 if scaled else 117116
    assert y.shape==(*slots.shape,len(a),3)
    assert slots.shape[:2]==(5,5) and np.isin(y,[0,1,2]).all()
    counts=np.stack([(y==i).sum((0,2)) for i in range(3)])
    assert counts.shape==(3,5,len(a),3) and (counts.sum(0)==slots.size//5).all()
    trials=counts[0].sum(0)
    boot=draw_by_task((y==0).reshape((*slots.shape,-1)),slots,reps,seed).mean(0)
    point=contrast(trials*(100./slots.size),scaled)
    joint=intervals(point,contrast(boot.reshape((reps,len(a),3)),scaled),tuple(point))
    assert all(p['joint'] is not None for p in joint['items'].values())
    status={}
    def pass_both(key,terms):
        return all(joint['items'][key+'_'+s]['direction']=='positive' for s in terms)
    for m in CODES:
        ok=pass_both(m,('gain','slope'))
        status[m]=dict(improved=ok,still_growing=ok and pass_both(m,['recent']))
    for l,r in PAIRS:
        key=l+'_'+r
        ok=pass_both(key,('all','late'))
        status[key]=dict(advantage=ok,expanded=ok and pass_both(key,['change']))
    grouped=windows(a,counts.swapaxes(2,3),n).swapaxes(2,3)
    assert grouped.shape==(3,5,5,3) and (grouped.sum(0)==slots.size//5).all()
    return dict(**joint,seed=seed,draws=reps,scaled=scaled,codes=CODES,ages=a,trials=slots.size,
                slots=int(sum(len(np.unique(x)) for bank in slots for x in bank)),
                counts=counts.tolist(),window=grouped.tolist(),status=status)


def outcome(d):
    z=d['safety'].astype(np.int8)+2*d['timeout'].astype(np.int8)
    assert np.array_equal(d['clean'],z==0) and z.max()<=2
    return z


def collect(root,scaled):
    import road_panel as road
    import seven_panel as old
    import road_scale_panel as rend
    import seven_scale_panel as oend
    from fixed_five import verify
    files={}
    previous={}
    hashes=set()
    slots=None
    rows=[]
    for a in (SCALE if scaled else NATIVE):
        if scaled:
            assert a in SCALE
            prev=a==100
            f='sevenScaleCheck97.json' if prev else f'roadScaleCheck{a}.json'
            source,kind=(oend,'seven') if prev else (rend,str(a))
            d,panel,slot=source.inspect(root,kind,True)
            names=[('v797' if prev else 'v117')+tag+str(a) for tag in road.ARMS]
            labels=names
            start=source.START
        else:
            source=old if a<=100 else road
            f=('seven' if a<=100 else 'road')+f'Point{a}.json'
            d,panel,slot=source.collect(root,a)
            names=[source.at(a,m)[0] for m in CODES]
            labels=CODES
            start='start'
        raw=road.report(f)
        assert json.loads(json.dumps(d,allow_nan=False))==raw
        verify(d)
        files[f]=road.digest(Path(f))
        if slots is None:
            slots=slot
        np.testing.assert_array_equal(slots,slot)
        np.testing.assert_array_equal(outcome(panel[start]),previous.setdefault('base',outcome(panel[start])))
        batch=[]
        for m,name,label in zip(CODES,names,labels,strict=True):
            z=outcome(panel[label])
            data=d['totals'][name]
            assert int((z==0).sum())==data['success']
            assert data['sha'] not in hashes
            hashes.add(data['sha'])
            if not scaled:
                h=d['training'][name]
                assert h['age']==1000*a and data['sha']==h['sha']
                for col in ('parent','first','pilot','initial','receipt'):
                    assert h[col]==previous.setdefault((source.origin(a),m,col),h[col])
            else:
                assert all(row['logs'][name]['gpu']==1 for row in d['records'])
            batch.append(z)
        rows.append(np.stack(batch,-1))
    y=np.stack(rows,-2)
    return y,slots,files


def run(root,scaled):
    y,slots,files=collect(root,scaled)
    d=analyze(y,slots,scaled)
    assert d['slots']==37530 and d['trials']==102400
    return dict(**d,inputs=files)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    assert sys.argv[2] in ('native','scale')
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='scale'),indent=2,allow_nan=False))

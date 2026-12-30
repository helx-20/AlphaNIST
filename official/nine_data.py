"""Reconstruct the common 9-arm panel from the two scheduled evaluation families."""
import json,sys
from pathlib import Path
import numpy as np
import torch
import seven_panel
import far_panel
import force_panel
import seven_scale_panel
import far_scale_panel
from seven_panel import BASE,digest
from force_panel import FLAGS,types,batch
from apex_panel import classify
from fixed_five import verify
from nine_stats import analyze,FIRST,LAST,N,METHODS

HERE=Path(__file__).resolve().parent
KEYS={'seven':('start','P','M','MR','D','DR','F','A'),
      'far':('start','P','M','MR','C','CR')}
assert tuple(seven_scale_panel.CELLS.values())==('plain','stayfresh','stayback','deepbag','backdeep','holdfour','stepwise')
assert tuple(far_scale_panel.CELLS.values())==('plain','stayfresh','stayback','forcefresh','forcestay')


def point(root,which,a,scaled):
    assert a in ((100,) if scaled else FIRST+LAST)
    if scaled:
        mod,f=(seven_scale_panel,'sevenScaleCheck97.json') if which=='seven' else (far_scale_panel,'farScaleCheck105.json')
        d,lookup,ix=mod.inspect(root,which,True)
        assert tuple(lookup)==tuple(d['order'])==(mod.START,*mod.CELLS)
        panel=dict(zip(KEYS[which],lookup.values(),strict=True))
        assert d['scale']==.6
    else:
        prefix,mod=('seven',seven_panel) if which=='seven' else (('force',force_panel) if a<=92 else ('far',far_panel))
        f=f'{prefix}Point{a}.json'
        d,panel,ix=mod.collect(root,a)
        assert d['at']==a*1000 and d['order'][0]==BASE and tuple(panel)[0]=='start'
    assert set(panel)==set(KEYS[which])
    verify(d)
    assert digest(Path(f))==digest(HERE/f)
    assert json.loads(json.dumps(d,allow_nan=False))==json.loads(Path(f).read_bytes())
    return d,panel,ix,{f:digest(Path(f))}


def flags(root,record,label):
    stem=record.get('files',{}).get(label,label)
    path=root/'fiveBanks'/str(record['seed'])/(stem+'.json')
    assert digest(path)==record['models'][label]['record']
    rows=json.loads(path.read_bytes())['trials']
    assert len(rows)==8 and all(r['flags']==FLAGS for r in rows)
    time=np.stack([r['length'] for r in rows])
    k=types(np.stack([r['outcome'] for r in rows]),time)
    return batch(classify(k,time)).astype(np.int8)


def read_age(root,a,scaled=False):
    files,seen,models,marks={},{},{},{}
    keys=None
    raw={}
    for group in KEYS:
        d,panel,index,source=point(root,group,a,scaled)
        files.update(source)
        ix=[{k:r[k] for k in ('seed','bank','initial','slots')} for r in d['records']]
        if keys is None:
            slots=index.copy()
            keys=ix
        assert keys==ix
        np.testing.assert_array_equal(slots,index)
        for m,label in zip(panel,d['order'],strict=True):
            SHA=d['totals'][label]['sha']
            assert (label,SHA)==models.setdefault(m,(label,SHA))
            assert all(r['models'][label]['sha']==SHA for r in d['records'])
            if scaled and m!='start':
                assert all(r['logs'][label]['gpu']==1 for r in d['records'])
            proof=[r['models'][label]['record'] for r in d['records']]
            assert proof==raw.setdefault(m,proof)
            if m not in seen:
                seen[m]=np.stack([flags(root,r,label) for r in d['records']])
            y=seen[m]
            assert y.shape==slots.shape
            for check,k in ((y==0,'clean'),((y>=1)&(y<=4),'safety'),(y==5,'timeout')):
                np.testing.assert_array_equal(check,panel[m][k])
            marks[m]=marks.get(m,0)+1
    assert set(seen)=={'start',*METHODS} and len(files)==2
    assert all(n==(2 if m in ('start','P','M','MR') else 1) for m,n in marks.items())
    return seen,slots,models,files


def collect(root,ages,scaled=False):
    files,models,known,raw={},{},set(),[]
    slots=None
    for a in ages:
        y,ix,info,f=read_age(root,a,scaled)
        if slots is None:
            slots=ix
            start=info['start']
            ref=y['start']
        assert start==info['start']
        np.testing.assert_array_equal(ref,y['start'])
        np.testing.assert_array_equal(slots,ix)
        for m in METHODS:
            label,sha=info[m]
            assert sha!=start[1] and sha not in known and label not in models
            known.add(sha)
            models[label]=sha
        raw.append(np.stack([y[m] for m in METHODS],axis=-1))
        files.update(f)
    assert len(models)==9*len(ages) and len(files)==2*len(ages)
    return np.stack(raw,axis=-2),slots,dict(inputs=files,models=models,start=start)


def run(root,scaled=False):
    y,ix,proof=collect(root,(100,) if scaled else FIRST+LAST,scaled)
    d=analyze(y,ix,scaled)
    assert d['trials']==N and d['slots']==37530
    return dict(**d,**proof)


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('native','scaled')
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='scaled'),indent=2,allow_nan=False))

"""One legacy training sequence, unchanged original engine and half inference noise."""
from pathlib import Path
import sys, json
import numpy as np
import torch
import quiet_scale as prev
from clean_pair import classes
from trend_scale import (make, CARDS, SEEDS, BANKS, HERE,
                         FACTORS, endpoint, metadata, digest)
from bend_panel import (released, verify, STAMP, TASKS, audit, five_log, summary, lanes,
                        indicators, check_slots, native)
from probe_stats import intervals
from pick_end_compare import draw_by_task

KEY='quietfive113'
SEED=137001
PIN='7278f56eafbc6d8ca375111cd40a1ab718e3bfbfbc0090688ea6f9e0c530dbc9'
CONTRAST=('slope','first','second','last','late_early')
# Basis is the three changes against 113k. Apply only after the paired draws.
M=np.array([[-.1,.1,.3],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[-.5,.5,.5]])


def estimate(success,slots,draws=5000):
    assert success.shape==(*slots.shape,4) and success.dtype==np.bool_
    assert slots.ndim==3 and slots.shape[:2]==(5,5)
    delta=success[...,1:].astype(np.int8)-success[...,:1]
    points=(delta.mean((0,1,2))*100.)@M.T
    sim=draw_by_task(delta,slots,draws,SEED).mean(0)@M.T
    a=dict(zip(CONTRAST,points,strict=True))
    b=dict(zip(CONTRAST,sim.T,strict=True))
    detail={}
    for j,k in enumerate(FACTORS):
        y=delta[...,j]
        detail[k]=dict(gain=int((y==1).sum()),loss=int((y==-1).sum()),
                       task_delta=y.sum((0,2)).tolist(),bank_delta=y.sum((1,2)).tolist())
    return dict(seed=SEED,draws=draws,detail=detail,**intervals(a,b,CONTRAST))


def main(root):
    f=HERE/'quietCheck136.json'
    assert digest(f)==PIN
    ref=json.loads(f.read_bytes())
    verify(ref)
    meta=prev.metadata(KEY)
    base=released(meta)
    assert base==prev.make(root,KEY) and base['multiplier']==.5
    assert ref['totals'][KEY]['success']==102138
    src={KEY:(prev.endpoint(root,KEY),base['sha'],digest(meta))}
    source={KEY:digest(meta)}
    for k in FACTORS:
        f = metadata(k)
        rec = released(f)
        assert rec == make(root,k)
        src[k] = (endpoint(root,k), rec['sha'], digest(f))
        source[k] = digest(f)
    assert len(src) == 4
    models = {n:(n,path) for n,(path,_,_) in src.items()}
    data = {n:[] for n in models}
    rows, slots = [], []
    for j,seed in enumerate(SEEDS):
        folder = root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt') == BANKS[seed]
        rec,raw,index = audit(folder,seed,models)
        assert rec['models'][KEY] == ref['records'][j]['models'][KEY]
        logs = {}
        for k,(path,sha,log) in src.items():
            row = rec['models'][k]
            assert row['sha'] == sha
            logs[k] = five_log('original',k,seed,row,path,log,folder)
            assert logs[k]['gpu'] == CARDS[j]
            data[k].append(lanes(folder/(k+'.json'),row,raw[k]))
        assert logs[KEY] == ref['records'][j]['logs'][KEY]
        rows.append(dict(**rec,logs=logs))
        slots.append(index)
    slots = np.stack(slots)
    check_slots(slots)
    d = dict(machine='original', prior=PIN, ages=[113000,114000,115000,116000], order=list(models), tasks=list(TASKS),
             trials=slots.size, slots=37530, manifest=STAMP, records=rows,
             totals=summary(rows,list(models)), evidence=source, scale={KEY:.5,**FACTORS})
    assert verify(d) == verify(ref) and d['totals'][KEY] == ref['totals'][KEY]
    panel = {k:indicators(*np.stack(v,axis=1)) for k,v in data.items()}
    for name,w in panel.items():
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert w[code].sum((0,2)).tolist() == d['totals'][name][f]
    d['causes']={}
    for name in models:
        counts=[]
        for j,s in enumerate(SEEDS):
            f=root/'fiveBanks'/str(s)/(name+'.json')
            assert digest(f)==rows[j]['models'][name]['record']
            z=np.array([y['outcome'] for y in json.loads(f.read_bytes())['trials']])
            y=classes(z.reshape(-1,5)).reshape(8,5,512).transpose(1,0,2).reshape(5,4096)
            assert np.array_equal(y==0,panel[name]['clean'][j])
            assert np.array_equal(y==3,panel[name]['timeout'][j])
            counts.append([np.bincount(line,minlength=4) for line in y])
        q=np.sum(counts,axis=0)
        assert q.sum()==102400 and q[:,0].sum()==d['totals'][name]['success']
        d['causes'][name]=q.tolist()
    return dict(**d, **estimate(np.stack([v['clean'] for v in panel.values()],axis=-1),slots))


if __name__ == '__main__':
    torch.set_num_threads(2)
    print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))

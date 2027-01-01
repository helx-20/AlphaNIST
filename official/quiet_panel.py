"""Same-policy paired success rates at fixed original engine and fixed five evaluation banks."""
from pathlib import Path
import sys, json
import numpy as np
import torch
from quiet_scale import (make, KEY, ORIGINAL, RECORD, CARDS, SEEDS, BANKS, HERE,
                         FACTORS, endpoint, metadata, digest)
from bend_panel import (released, verify, STAMP, TASKS, audit, five_log, summary, lanes,
                        indicators, check_slots, native)
from probe_stats import intervals
from pick_end_compare import draw_by_task

SEED = 136001


def estimate(success, slots, draws=5000):
    assert success.shape == (*slots.shape, 3) and success.dtype == np.bool_
    assert slots.ndim == 3 and slots.shape[:2] == (5,5)
    delta = success[...,1:].astype(np.int8)-success[...,:1]
    means = delta.mean((0,1,2))*100.
    boot = draw_by_task(delta, slots, draws, SEED).mean(0)
    groups = {}
    for j, name in enumerate(FACTORS):
        y = delta[...,j]
        groups[name] = dict(gain=int((y==1).sum()), loss=int((y==-1).sum()),
            task_delta=y.sum((0,2)).tolist(), bank_delta=y.sum((1,2)).tolist())
    pts = dict(zip(FACTORS, means, strict=True))
    sims = dict(zip(FACTORS, boot.T, strict=True))
    return dict(draws=draws, seed=SEED, detail=groups, **intervals(pts, sims, tuple(FACTORS)))


def main(root):
    ref = json.loads((HERE/'bendPoint113.json').read_bytes())
    verify(ref)
    path, case = native.source(root, KEY)
    assert case == ref['training'][KEY] and case['sha'] == ORIGINAL == digest(path)
    src = {KEY:(path, ORIGINAL, case['log'])}
    source = {KEY:RECORD}
    for k in FACTORS:
        f = metadata(k)
        rec = released(f)
        assert rec == make(root,k)
        src[k] = (endpoint(root,k), rec['sha'], digest(f))
        source[k] = digest(f)
    assert len(src) == 3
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
    d = dict(machine='original', at=113000, order=list(models), tasks=list(TASKS),
             trials=slots.size, slots=37530, manifest=STAMP, records=rows,
             totals=summary(rows,list(models)), evidence=source, scale={KEY:1.,**FACTORS})
    assert verify(d) == verify(ref) and d['totals'][KEY] == ref['totals'][KEY]
    panel = {k:indicators(*np.stack(v,axis=1)) for k,v in data.items()}
    for name,w in panel.items():
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert w[code].sum((0,2)).tolist() == d['totals'][name][f]
    return dict(**d, **estimate(np.stack([v['clean'] for v in panel.values()],axis=-1),slots))


if __name__ == '__main__':
    torch.set_num_threads(2)
    print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))

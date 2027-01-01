"""Descriptive crossing of failure modes at a common seed, lane and evaluation episode."""
from pathlib import Path
import json,sys
import numpy as np
from clean_pair import classes
from clean_panel import digest, SEEDS


def cubes(x):
    assert x.ndim == 2 and x.shape[1] == 3 and np.isin(x,range(4)).all()
    full = np.bincount(x @ np.array([16,4,1]), minlength=64).reshape(4,4,4)
    assert full.sum()==len(x)
    return full


def read(root, f):
    d=json.loads(f.read_bytes())
    names=d['order']
    assert names == ['b116bendw113','quietfive113','quietsix113']
    assert [d['scale'][k] for k in names] == [1.,.5,.6]
    groups=[]
    for seed,r in zip(SEEDS[1:],d['records'],strict=True):
        rows=[]
        assert r['seed']==seed
        ref=None
        for k in names:
            src=root/'fiveBanks'/str(seed)/(k+'.json')
            assert digest(src)==r['models'][k]['record']
            a=json.loads(src.read_bytes())
            assert a['bank']==r['bank'] and (a['horizon_steps'],a['quick_per_task'])==(375,4096)
            b=a['trials']
            assert len(b)==8
            sig=[]
            for j,t in enumerate(b):
                assert t['seed']==seed+j and t['initial']==r['initial'][j]
                assert t['sha']==r['models'][k]['sha'] and t['factor']==.9 and not t['excluded']
                assert t['lane']==list(range(2560))
                sig.append((t['slots'],t['task'],t['flags']))
            if ref is None:
                ref=sig
            assert sig==ref
            flags=np.array([t['outcome'] for t in b])
            assert flags.shape == (8,2560,5) and np.isin(flags,[0,1]).all()
            y=classes(flags.reshape(-1,5))
            assert int((y==0).sum())==r['models'][k]['success']
            rows.append(y)
        groups.append(cubes(np.stack(rows,axis=-1)))
    joint=np.sum(groups,axis=0)
    assert joint.sum()==102400
    for i,k in enumerate(names[1:],1):
        tab=joint.sum(axis=3-i)
        p=d['detail'][k]
        assert tab[0,1:].sum()==p['loss'] and tab[1:,0].sum()==p['gain']
    return dict(panel=digest(f),order=names,classes=['success','force','other_safety','timeout'],
                by_bank=np.stack(groups).tolist(),joint=joint.tolist())


if __name__=='__main__':
    print(json.dumps(read(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))

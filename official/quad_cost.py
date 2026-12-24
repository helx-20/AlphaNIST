"""Compare realized times and end-of-iteration LR on the two and four worker no-fork runs."""
from pathlib import Path
import json
import sys
from hashlib import sha256
import numpy as np

from renew_time import read_log
from quad_check import inspect


def rates_after(lines,updates,workers,initial):
    events=[x.split() for x in lines if x.startswith('POOL_UPDATE ')]
    assert len(events)==workers*updates
    rows=[]
    for j in range(74,74+workers):
        part=[x for x in events if int(x[1])==j]
        assert [int(x[2]) for x in part]==list(range(1,updates+1))
        assert all(len(x)==5 and float(x[3])==.006 for x in part)
        rows.append([float(x[4]) for x in part])
    assert all(x==rows[0] for x in rows[1:])
    assert [float(x.split()[-1]) for x in lines if x.startswith('AUDIT ')]==[initial]+rows[0][:-1]
    return rows


def blocks(lines,updates,final,workers,initial):
    audit=[x.split() for x in lines if x.startswith('AUDIT ')]
    assert [int(x[1]) for x in audit]==list(range(32,updates*32+1,32))
    assert all(x[-2]=='lr' for x in audit)
    per_rank=rates_after(lines,updates,workers,initial)
    rates=per_rank[0]
    assert min(rates)>0 and max(rates)<=.0100001 and rates[-1]==final and np.isfinite(rates).all()
    def stats(v):
        a=np.array(v)
        return dict(n=len(v),mean=float(a.mean()),quantiles=np.quantile(a,[0,.1,.5,.9,1]).tolist(),
                    near_floor=int(np.count_nonzero(a<=1.0001e-5)),final=v[-1])
    return per_rank,dict(all=stats(rates),windows=[stats(rates[t:t+1000]) for t in range(0,updates,1000)])


def summarize(root,n,workers):
    assert n in (36,4000) and workers in (2,4)
    stem=('Search' if workers==2 else 'Quad')+f'GrowplainS74U{n}'
    proof=(root/(stem+'.json')).read_bytes()
    raw=(root/(stem+'.log')).read_bytes()
    d=json.loads(proof)
    assert d['log']==sha256(raw).hexdigest() and d['stem']==stem and d['arm']=='control'
    assert d['age']==72000+n and d['updates']==d['entropy_on']==n and d['entropy_off']==d['solver_faults']==0
    assert [r['seed'] for r in d['ranks']]==list(range(74,74+workers))
    assert d['total']['steps']==workers*n*32*4096
    assert d['total']['failed']==d['total']['unique_failed_starts']
    lines=raw.decode().splitlines()
    rates,c=blocks(lines,n,d['lr'],workers,d['initial_lr'])
    trace=None
    if workers==4:
        trace=inspect(lines,n,d['initial_lr'],rates)
        assert trace==d['quad'] and trace['inner']==n*20
    else:
        assert not any(x.startswith('FOUR_') for x in lines)
    clock=read_log(root,stem,workers) if n==4000 else None
    if clock:
        assert clock['log']==d['log'] and clock['model']==d['model']
    r=dict(proof=sha256(proof).hexdigest(),log=d['log'],total=d['total'],parent=d['parent'],
           model=d['model'],workers=workers,updates=n,initial_lr=d['initial_lr'],end_rates=c,
           trace=trace,clock=clock)
    return r


def run(root,n):
    out={m:summarize(root,n,k) for m,k in [('plain',2),('quad',4)]}
    a,b=out.values()
    assert a['parent']==b['parent'] and a['initial_lr']==b['initial_lr']
    assert a['total']['steps']*2==b['total']['steps']
    assert a['model']['sha']!=b['model']['sha']
    assert json.loads((root/f'QuadGrowplainS74U{n}.json').read_bytes())['restart']['control']==a['proof']
    return out


if __name__=='__main__':
    print(json.dumps(run(Path.cwd(),int(sys.argv[1])),indent=2,allow_nan=False))

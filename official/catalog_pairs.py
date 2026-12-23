"""Check the three history rules and the whole-bank control against their independently audited streams."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from catalog_proof import DIVISOR,schedule
from five_banks import OFFICIAL
from joint_compare import verified
from light_report import checkpoint,STEPS
from pool_catalog import SEEDS,SIZE,WIDTH
from state_risk import digest,load

METHODS=tuple(DIVISOR)
RISK='93ce584f7d152845e0eb374610c93a145f9cc8117eeec7f4b8b9916f343f4e55'
FLAT='1ccc484f4963d579cd253277fb77e59354d5b358b825fa86f93a28f82120624e'


def context(n,records):
    assert n in (36,5000) and tuple(records)==METHODS
    a=records['histplain']
    for m,r in records.items():
        assert r['start']==OFFICIAL and not r['solver_faults'] and r['updates']==n
        assert r['total']['steps']==n*STEPS
        assert r['arm']==('tree' if DIVISOR[m] else 'control')
        for k in ('entropy','initial_lr'):
            assert r[k]==a[k]
        for k in ('bank','sha','model','inputs','size','mean_score'):
            assert r['reference'][k]==a['reference'][k]
        for k in ('open','closed','change_before'):
            assert a['schedule'][k]==r['schedule'][k]
        assert r['reference']['table']==(FLAT if m=='flatplain' else RISK)
        t=r['history']
        assert t['classifier_fixed'] and t['method']==m and t['denominator']==DIVISOR[m]
        assert [x['tick'] for x in t['updates']]==schedule(m,n)
        for j,seed in enumerate(SEEDS):
            x,y=a['ranks'][j],r['ranks'][j]
            assert y['seed']==seed and len(y['versions'])==len(t['updates'])
            for key in ('material','stream'):
                assert x[key]==y[key]
            for key in ('batch0','initial'):
                assert (x[key]==y[key])==(m!='flatplain')
            assert bool(y['branches'])==bool(DIVISOR[m])
    assert len({v['model']['sha'] for v in records.values()})==len(records)


def common(rows,before):
    assert tuple(rows)==METHODS
    stream=lambda d:d['draw_summary']['uniforms']
    n=min(len(stream(t)) for t in rows.values())
    base=rows['histplain']
    assert WIDTH<=before<=n
    for m,r in rows.items():
        assert torch.equal(r['p'],base['p']) and len(r['p'])==SIZE
        assert torch.equal(stream(r)[:n],stream(base)[:n])
        if m=='flatplain':
            assert (r['q']==1./SIZE).all() and not torch.equal(r['first'],base['first'])
        else:
            assert torch.equal(r['q'],base['q']) and torch.equal(r['first'],base['first'])
            left,right=[d['draw_summary']['resets'][:before,1] for d in (r,base)]
            assert torch.equal(left,right)
    return n


def run(root,n):
    assert SEEDS==(66,67)
    records={}
    sources={}
    for m in METHODS:
        stem=f'Search{m.capitalize()}S66U{n}'
        file=Path(stem+'.json')
        log=Path(stem+'.log')
        d=json.loads(file.read_bytes())
        assert d['stem']==stem and d['log']==digest(log)
        assert d['model']==checkpoint(verified(log,54000+n,offset=1000),n+1000,.006)
        records[m]=d
        sources[m]=digest(file)
    context(n,records)
    matched=[]
    for j,s in enumerate(SEEDS):
        prefix={}
        for m,d in records.items():
            path=root/'target20'/'search'/d['stem']/f"{d['arm']}-{s}.pt"
            assert digest(path)==d['ranks'][j]['record']
            r=load(path)
            prefix[m]={k:r[k] for k in ('first','p','q','draw_summary')}
            del r
        width=min(records[m]['ranks'][j]['versions'][0] for m in METHODS if m!='flatplain')
        count=common(prefix,width)
        matched.append(dict(seed=s,uniforms=count,risk_starts=width))
        del prefix
    totals={k:v['total'] for k,v in records.items()}
    return dict(updates=n,steps=n*STEPS,parent=OFFICIAL,sources=sources,common=matched,totals=totals)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

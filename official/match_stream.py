"""Independently replay the four tapes through the end of update 1,000 on the training host."""
import json
from pathlib import Path
import sys
import torch

from flat_source import TABLE,RATIO
from grow_source import PARENTS
from state_risk import load,digest
from target_training import fingerprint

RUNS={'reclose59':'SearchGrowplainS68U1000','growplain59':'SearchGrowplainS68U7000',
      'matchclose59':'SearchMatchcloseS68U1000','matchopen59':'SearchMatchopenS68U1000'}
RISK=tuple(RUNS)[:2]
FLAT=tuple(RUNS)[2:]


def segment(path,meta,seed,name,prior=None):
    assert name in (*RUNS,'lagclose59') and meta['seed']==seed
    assert (name=='lagclose59')==(prior is not None)
    assert digest(path)==meta['record']
    d=load(path)
    assert d['mode']=='control' and d['seed']==seed
    s=d['draw_summary']
    assert s['after']==([64000,128000,192000] if name=='growplain59' else [])
    assert s['seed']==760000+seed and s['tick']==(224000 if name=='growplain59' else 32000)
    p,q=d['p'],d['q']
    t,w=(TABLE,RATIO) if name in FLAT else (PARENTS['growplain']['table'],PARENTS['growplain']['ratio'])
    if prior is not None:
        assert name=='lagclose59' and len(prior)==2 and prior[0] not in (t,TABLE)
        t,w=prior
    assert fingerprint([p,q])==t and fingerprint([(p/q).float()])==w
    assert torch.equal(s['versions'][0],q)
    at=s['resets'][:,0]//4096
    assert (at[1:]>=at[:-1]).all() and at[0]==0 and at[-1]<=s['tick']
    # The reference update at 64,000 steps is well outside this prefix.
    end=int((at<=32000).sum())
    assert end>=4096 and (end==s['total'])==(name!='growplain59')
    u=s['uniforms'][:end].clone()
    ids=s['resets'][:end,1].long().clone()
    assert u.shape==ids.shape==(end,) and u.dtype==torch.float64
    assert torch.isfinite(u).all() and (u>=0).all() and (u<1).all()
    cdf=q.cumsum(0)
    cdf[-1]=1.
    assert torch.equal(torch.searchsorted(cdf,u,right=True),ids)
    if name in FLAT:
        assert torch.equal(ids,(u*262144).long())
    assert torch.equal(ids[:4096],d['first'])
    assert fingerprint([u[:4096]])==meta['stream'] and fingerprint([ids[:4096]])==meta['batch0']
    return u,ids


def compare(data,seed):
    assert set(data)==set(RUNS)
    def check(names):
        n=min(len(data[m][0]) for m in names)
        a,b=data[names[0]]
        for k in names:
            u,ids=data[k]
            assert len(u)==len(ids)
            assert torch.equal(a[:n],u[:n])
            if len(names)==2:
                assert torch.equal(b[:n],ids[:n])
        return dict(size=n,uniform=fingerprint([a[:n]]),slots=fingerprint([b[:n]]) if len(names)==2 else None)
    all_rows=check(tuple(RUNS))
    length=all_rows['size']
    return dict(seed=seed,counts={k:len(d[0]) for k,d in data.items()},common=all_rows,
                risk=check(RISK),flat=check(FLAT),
                same_slot=int((data[RISK[0]][1][:length]==data[FLAT[0]][1][:length]).sum()))


def run(root):
    records={}
    audits={}
    for key,name in RUNS.items():
        f=Path(name+'.json')
        records[key]=d=json.loads(f.read_bytes())
        assert d['stem']==name and d['start']==PARENTS['growplain']['actor']
        assert d['initial_lr']==PARENTS['growplain']['lr']
        assert d['log']==digest(f.with_suffix('.log')) and d['solver_faults']==0
        audits[key]=digest(f)
    rows=[]
    for rank,seed in enumerate((68,69)):
        dots={k:segment(root/'target20'/'search'/stem/f'control-{seed}.pt',
                        records[k]['ranks'][rank],seed,k) for k,stem in RUNS.items()}
        rows.append(compare(dots,seed))
        del dots
    return dict(audits=audits,through=32000,by_seed=rows)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))

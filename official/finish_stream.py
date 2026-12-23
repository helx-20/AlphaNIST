"""Within a 64k parent, check common draws, matched reset laws and the first eight pre-branch actions."""
import json
from pathlib import Path
import sys
import torch

from finish_audit import sequence
from finish_lock import SEEDS,TRIALS,ORIGINS,source,spec
from finish_state import doc,TRAIN
from state_risk import load,digest
from target_training import fingerprint


def first_actions(b,c):
    def check(r):
        assert len(r['before'])==len(r['after'])==len(r['actions'])==32
        assert all(v!=w for v,w in zip(r['before'],r['after'],strict=True))
        return sum(v==w for v,w in zip(r['after'][:-1],r['before'][1:],strict=True))
    chain=[check(row) for row in (b,c)]
    assert b['seed']==c['seed'] and b['before'][0]==c['before'][0] and b['after'][0]==c['after'][0]
    assert b['actions'][0]==c['actions'][0]
    out=dict(chain=chain)
    for kind in ('before','after','actions'):
        matched=[x==y for x,y in zip(b[kind],c[kind],strict=True)]
        out[kind]=dict(first_eight=sum(matched[:8]),before_split=matched[:8],after_split=sum(matched[8:]))
    return out


def align(tapes,rank):
    assert rank in (0,1) and len(tapes)==3
    a,b,c=tapes
    n=min(len(row[0]) for row in tapes)
    h=min(len(b[0]),len(c[0]))
    assert h>=n>=4096
    for u,ids in tapes:
        assert u.ndim==ids.ndim==1 and u.shape==ids.shape
        assert torch.equal(u[:n],a[0][:n])
    assert torch.equal(b[0][:h],c[0][:h]) and torch.equal(b[1][:h],c[1][:h])
    assert not torch.equal(a[1][:4096],b[1][:4096])
    return dict(seed=SEEDS[rank],lengths=[len(t[0]) for t in tapes],common=n,risk_common=h,
                uniform=fingerprint([a[0][:n]]),risk_slots=fingerprint([b[1][:h]]),
                common_with_flat=int((a[1][:n]==b[1][:n]).sum()))


def run(root,origin,n):
    assert origin in ORIGINS
    names=[m for m in TRIALS if source(m)==origin]
    assert [m[-1] for m in names]==list('abc')
    meta,anchor=doc()
    audits={}
    records=[]
    for name in names:
        stem,arm=spec(name,n)
        path=Path(stem+'.json')
        a=json.loads(path.read_bytes())
        entry=meta[name]
        assert (a['stem'],a['method'],a['arm'],a['code'])==(stem,name,arm,TRAIN)
        assert a['solver_faults']==0 and a['updates']==n and a['entropy']==0.
        assert a['anchors']==anchor and a['seeds']==list(SEEDS) and a['log']==digest(path.with_suffix('.log'))
        assert a['table']==entry['table'] and a['ratio']==entry['ratio']
        assert a['start']==entry['actor'] and a['classifier']==entry['model'] and a['risk']==entry['risk']
        assert a['source']==entry['source'] and a['initial_lr']==entry['lr']
        assert len(a['first_score'])==(2 if arm=='tree' else 0)
        records.append(a)
        audits[name]=digest(path)
    a,b,c=records
    for k in ('initial','first','table','ratio'):
        assert a[k]!=b[k]==c[k]
    results=[]
    for j,s in enumerate(SEEDS):
        tapes=[]
        for name,item in zip(names,records,strict=True):
            rank=item['ranks'][j]
            assert rank['seed']==s and rank['initial']==item['initial'][j]
            path=root/'target20'/'search'/item['stem']/f"{item['arm']}-{s}.pt"
            assert digest(path)==rank['record']
            raw=load(path)
            u,ids,first=sequence(raw,raw['p'],raw['q'],s,meta[name])
            assert first==item['first'][j]
            assert rank['stream']==first[0] and rank['batch0']==first[1]
            tapes.append((u,ids))
            del raw
        assert a['first'][j][0]==b['first'][j][0]==c['first'][j][0]
        r=align(tapes,j)
        r['risk_actions']=first_actions(b['actions'][j],c['actions'][j])
        r['initial_rng_common']=all(a['actions'][j][s][0]==b['actions'][j][s][0] for s in ('before','after'))
        results.append(r)
        del tapes
    return dict(source=origin,anchors=anchor,audits=audits,updates=n,order=names,ranks=results)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),indent=2,allow_nan=False))

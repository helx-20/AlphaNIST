"""Count actual reset matches under the three closed-entropy laws on the training host."""
from itertools import combinations
from pathlib import Path
import json
import sys

import torch
from grow_source import PARENTS
from state_risk import load,digest
from target_training import fingerprint
from match_stream import segment,RUNS

MODELS=('reclose59','lagclose59','matchclose59')
TRIALS={**RUNS,'lagclose59':'SearchLagcloseS68U1000'}


def common(tapes,task):
    assert tuple(tapes)==MODELS
    n=min(len(v[0]) for v in tapes.values())
    assert n>=4096
    u=tapes[MODELS[0]][0][:n]
    assert all(torch.equal(v[:n],u) and len(v)==len(x) for v,x in tapes.values())
    pairs={}
    for a,b in combinations(MODELS,2):
        x=tapes[a][1][:n]
        y=tapes[b][1][:n]
        equal=x==y
        same=task[x]==task[y]
        assert (same|~equal).all()
        pairs[a+'_vs_'+b]=dict(same=int(equal.sum()),task=int(same.sum()),
                                initial_slots=int(equal[:4096].sum()),initial_task=int(same[:4096].sum()))
    return dict(size=n,stream=fingerprint([u]),counts={k:len(v[0]) for k,v in tapes.items()},pairs=pairs)


def run(root):
    folder=root/'target20'/'search'
    entry=PARENTS['growplain']
    records={}
    proofs={}
    for m in MODELS:
        name=TRIALS[m]
        path=Path(name+'.json')
        r=json.loads(path.read_bytes())
        assert r['log']==digest(path.with_suffix('.log')) and r['start']==entry['actor']
        assert r['initial_lr']==entry['lr'] and r['seeds']==[68,69]
        assert r['entropy']==0 and r['updates']==1000 and r['stem']==name and r['solver_faults']==0
        assert r['age']==59000 and r['base']==58000 and r['total']['steps']==262144000
        proofs[m]=digest(path)
        records[m]=r
    rows=[]
    for j,s in enumerate((68,69)):
        parent=folder/entry['job']/f'control-{s-2}.pt'
        assert digest(parent)==entry['records'][j]
        d=load(parent)
        assert d['draw_summary']['after']==[64000,128000]
        _,earlier,later=d['draw_summary']['versions']
        p=d['p']
        assert fingerprint([p,later])==entry['table']
        prior=(fingerprint([p,earlier]),fingerprint([(p/earlier).float()]))
        assert prior==(records['lagclose59']['table'],records['lagclose59']['reference']['ratio'])
        task=d['slots']['cells'].long()%5
        del d
        tapes={}
        for m in MODELS:
            r=records[m]
            f=folder/r['stem']/f'control-{s}.pt'
            v,x=segment(f,r['ranks'][j],s,m,prior if m=='lagclose59' else None)
            assert fingerprint([v[:4096]])==r['first'][j][0]
            assert fingerprint([x[:4096]])==r['first'][j][1]
            tapes[m]=(v,x)
        rows.append(dict(seed=s,**common(tapes,task)))
    return dict(audits=proofs,by_seed=rows)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))

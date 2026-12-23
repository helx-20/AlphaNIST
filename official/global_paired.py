"""Same-age global sampling contrasts on paired slots. Screening is conditional on this seed."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from development_pairs import estimate
from five_banks import OFFICIAL
from five_development import run as official
from fixed_five import STAMP,TASKS,SEEDS,verify
from global_suite import run as suite,key,ARMS
from long_panel import read_lanes,indicators
from refresh_endpoint import compare
from state_risk import digest

REFERENCES=('adaptive54','adaptive')
FIELDS=('clean','safety','timeout','by100')
GROUPS={'pool':ARMS[:2],'flow':ARMS[2:],'both':ARMS}


def analysis(panel,slots,reps=5000):
    selected=tuple(a for a in ARMS if a in panel)
    assert selected in GROUPS.values() and set(panel)==set(selected+REFERENCES)
    measures={k:indicators(*a) for k,a in panel.items()}
    counts={m:{k:int(v.sum()) for k,v in a.items()} for m,a in measures.items()}
    by_task={m:{k:v.sum((0,2)).tolist() for k,v in a.items()} for m,a in measures.items()}
    for d in counts.values():
        assert d['clean']+d['safety']+d['timeout']==slots.size
    paths=list(zip(selected[::2],selected[1::2],strict=True))
    if selected==ARMS:
        paths.extend(zip(ARMS[:2],ARMS[2:],strict=True))
    paths.extend((ref,a) for ref in REFERENCES for a in selected)
    pairs={}
    for ref,m in paths:
        row=compare(panel,slots,ref,m,reps)
        for k,v in row['outcomes'].items():
            assert v['net']==counts[m][k]-counts[ref][k]
            assert v['by_task']==np.subtract(by_task[m][k],by_task[ref][k]).tolist()
        pairs[m+'_minus_'+ref]=row
    interaction=None
    if selected==ARMS:
        # (split - no split) with refresh minus the same gap under frozen scores.
        sign=dict(flowtree=1,flowplain=-1,pooltree=-1,poolplain=1)
        terms={k+'_'+f:measures[k][f] for k in sign for f in FIELDS}
        formula={f:{k+'_'+f:c for k,c in sign.items()} for f in FIELDS}
        interaction=estimate(terms,slots,formula,reps)
        for f,row in interaction.items():
            for p,q in [('flowtree_minus_flowplain','pooltree_minus_poolplain'),
                        ('flowtree_minus_pooltree','flowplain_minus_poolplain')]:
                for k in ('net','by_task','by_bank'):
                    a,b=(pairs[u]['outcomes'][f][k] for u in (p,q))
                    np.testing.assert_array_equal(row[k],np.subtract(a,b))
    return dict(counts=counts,by_task=by_task,pairs=pairs,interaction=interaction)


def run(root,age,group):
    report,panel,slots=suite(root,age,GROUPS[group])
    p=Path('officialFive.json')
    base=json.loads(p.read_bytes())
    assert verify(report)==verify(base) and base==official(root,55)
    assert base['totals']['official']['sha']==OFFICIAL
    raw,ix=read_lanes(root,[base])
    assert np.array_equal(slots,ix)
    panel['adaptive54']=raw['official']
    result=analysis(panel,slots)
    assert result['counts']['adaptive54']['clean']==100823
    for arm in (*GROUPS[group],'adaptive'):
        counts=result['by_task'][arm]
        rec=report['totals'][key(arm,age)]
        assert counts['clean']==rec['by_task']
        assert all(counts[k]==rec[k] for k in ('safety','timeout'))
    if age==59000:
        v=json.loads(Path('adaptiveFive59000.json').read_bytes())
        assert verify(v)==verify(report)
        for a,b in zip(v['records'],report['records'],strict=True):
            for k in ('models','logs'):
                assert a[k]['adaptive59']==b[k]['adaptive59']
        assert result['counts']['adaptive']['clean']==100834
    return dict(**report,group=group,start=digest(p),banks=list(SEEDS),fixed_suite=STAMP,
                arm_names={a:key(a,age) for a in (*GROUPS[group],'adaptive')},
                closed_endpoint=age==59000,bootstrap=5000,**result)


if __name__=='__main__':
    assert len(sys.argv)==4
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2,allow_nan=False))

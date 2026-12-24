"""Pre-existing factorial. Check interval resolution with more draws, holding the test suite fixed."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from matched_outcomes import pinned,one,SEEDS,check_slots,estimate,indicators,specification
from state_risk import digest

FILE=Path(__file__).resolve().with_name('match77factorial.json')
PIN='3f6a22ab54af9926dab346d7eab670161f08ed961c1a0dcd941925f28993e863'


def run(root):
    assert digest(FILE)==PIN
    original=json.loads(FILE.read_bytes())
    models,old,plan=pinned(root,False)
    records,panels,slots=zip(*(one(root,s,models,old,plan) for s in SEEDS))
    assert list(records)==original['records']
    slots=np.stack(slots)
    check_slots(slots)
    values={k:indicators(*np.stack([r[k] for r in panels],axis=1))['clean'] for k in models}
    spec=specification(False)
    first=estimate(values,slots,spec,reps=5000)
    for k,v in first.items():
        o=original['parts'][k]['clean']
        for f in ('net','by_task','by_bank'):
            assert v[f]==o[f]
        np.testing.assert_allclose(v['macro']['interval'],o['macro']['interval'],atol=1.e-12,rtol=0.)
    result={}
    for reps in [20000,100000]:
        info=estimate(values,slots,spec,reps=reps)
        for k,row in info.items():
            for f in ('net','by_task','by_bank'):
                assert row[f]==first[k][f]
        result[str(reps)]={k:d['macro'] for k,d in info.items()}
    return dict(reference=PIN,seed=7341,intervals=result,
                tasks=first['interaction']['by_task'],total=first['interaction']['net'])


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

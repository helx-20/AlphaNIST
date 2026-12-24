"""Create a small provenance record without inspecting evaluation outcomes or later checkpoints."""
import json
from pathlib import Path
import sys

from flat_state import NAME,TRAIN,TABLE,RATIO
from flat_transfer import lookup
from light_report import checkpoint
from state_risk import digest,load


def read(root):
    p,r=lookup(root,NAME,64000)
    assert r['age']==64000 and r['method']==NAME=='flatplain'
    assert r['stem']=='SearchFlatplainS68U7000' and r['code']==TRAIN
    assert r['solver_faults']==0 and r['entropy_on']==6000 and r['entropy_off']==0
    assert r['table']==TABLE and r['ratio']==RATIO and r['prefix']==r['log']
    assert r['model']==checkpoint(p,11000,.006)
    assert [g['lr'] for g in load(p)['optimizer_state_dict']['param_groups']]==[r['lr']]
    return dict(**{k:r[k] for k in ('stem','code','age','lr','entropy_on','entropy_off','table','ratio',
                                   'solver_faults','prefix','pilot')},
                **{k:r['model'][k] for k in ('observations','optimizer_steps','sha')},
                release=digest(p.parent/'record.json'))


if __name__=='__main__':
    print(json.dumps(read(Path(sys.argv[1])),indent=2,allow_nan=False))

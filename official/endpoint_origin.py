"""Direct comparison of the 59k endpoints with the common 53k policy."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fixed_five import STAMP,SEEDS,TASKS
from long_panel import indicators,read_lanes
from refresh_endpoint import compare
from start_series import starting
from state_risk import digest


def run(root):
    early,sl,files=starting(root,with_split=False)
    p=Path('refreshFive59000.json')
    q=Path('refreshEndpoint54.json')
    r=json.loads(q.read_bytes())
    assert r['evaluation']==digest(p) and r['manifest']==STAMP
    late,ids=read_lanes(root,[json.loads(p.read_bytes())])
    assert np.array_equal(sl,ids)
    assert list(late)==['plain59','fixed59','fresh59']
    panel={'base53':early['base53'],**late}
    counts={m:{k:int(v.sum()) for k,v in indicators(y,t).items()} for m,(y,t) in panel.items()}
    assert {m:counts[m] for m in late}==r['totals']
    changes={m:compare(panel,sl,'base53',m) for m in late}
    for name,v in changes.items():
        for k,metric in v['outcomes'].items():
            assert metric['net']==counts[name][k]-counts['base53'][k]
    for v in r['pairs'].values():
        for k,z in v['outcomes'].items():
            left=changes[v['reference']]['outcomes'][k]
            right=changes[v['candidate']]['outcomes'][k]
            for label in ('by_bank','by_task'):
                assert np.subtract(right[label],left[label]).tolist()==z[label]
    return dict(manifest=STAMP,banks=list(SEEDS),tasks=list(TASKS),trials=sl.size,
                initial=files,endpoint=digest(q),counts=counts,changes=changes)


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))

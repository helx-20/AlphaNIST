"""Pre-action retreat windows and the shared 48-estimand comparison across geometry rules."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from single_data import batches,identity,MODES
from single_fit import grouping,difference,weights,block_sample,comparisons
from single_check import labels
from path_approach_check import test_alarm
from path_geometry import before as first
from path_retreat import before as retreat

METHODS=('original','approach','retreat')


def family(panel,seed):
    rng=np.random.default_rng(seed)
    assert panel.shape[:2]==(4,48)
    a=difference(panel.sum(1))
    draws=np.stack([difference(block_sample(weights(rng),x)) for x in panel],1)
    if seed==8645:
        keys=labels(MODES)
    else:
        assert seed==8646
        keys=labels([f'{m}_{k}' for m in MODES for k in METHODS])
    return dict(seed=seed,**comparisons(keys,a,draws))


def run(rows):
    assert len(rows)==384
    first_group=np.array([[grouping(x,first(x['policy'])) for x in rows[192+j::4]]
                          for j in range(4)])
    second_group=np.asarray(test_alarm(rows)['bins'])
    third=np.asarray([[grouping(x,retreat(x['policy'],x['task'])) for x in rows[192+j::4]]
                       for j in range(4)])
    for b in (first_group,second_group):
        np.testing.assert_array_equal(b.sum(2),third.sum(2))
    all_bins=np.stack((first_group,second_group,third),2)
    assert all_bins.shape==(4,48,3,2,3,4)
    only=family(third,8645)
    guard=family(all_bins,8646)
    assert only['requested']==16 and guard['requested']==48
    for k,v in only['comparisons'].items():
        m,field=k.split('_',1)
        q=guard['comparisons'][m+'_retreat_'+field]
        if v and q: assert q['point']==v['point']
    return dict(retreat=only,joint=guard,bins=third.tolist())


if __name__=='__main__':
    torch.set_num_threads(1)
    r=run(list(batches(Path(sys.argv[1]),'probe')))
    print(json.dumps(dict(**identity('probe'),modes=MODES,**r),separators=(',',':'),allow_nan=False))

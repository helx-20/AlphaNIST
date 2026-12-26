"""Audit a pre-action approach alarm on held-out intervention histories."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from single_data import batches,identity,MODES
from single_fit import grouping,difference,weights,block_sample,comparisons
from single_check import labels
from path_approach import before


def test_alarm(rows):
    assert len(rows)==384
    panel=np.array([[grouping(x,before(x['policy'],x['task'])) for x in rows[192+j::4]]
                    for j in range(4)])
    assert panel.shape==(4,48,2,3,4)
    rng=np.random.default_rng(8644)
    a=difference(panel.sum(1))
    draws=np.stack([difference(block_sample(weights(rng),x)) for x in panel],1)
    return dict(seed=8644,bins=panel.tolist(),**comparisons(labels(MODES),a,draws))


if __name__=='__main__':
    torch.set_num_threads(1)
    rows=list(batches(Path(sys.argv[1]),'probe'))
    print(json.dumps(dict(**identity('probe'),modes=MODES,**test_alarm(rows)),
                     separators=(',',':'),allow_nan=False))

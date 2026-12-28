"""Fourteen secondary paired contrasts. No selection by checkpoint or noise."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from wide_scale_panel import CELLS,START,inspect,spec,digest
from wide_stats import order,analyze
from wide_panel import at,BASE


def compute(root):
    path=Path('wideScaleCheck97.json')
    data=path.read_bytes()
    assert data==(spec.HERE/path.name).read_bytes()
    report,panel,slots=inspect(root,'wide',True)
    assert json.loads(data)==json.loads(json.dumps(report,allow_nan=False))
    keys=[START,*CELLS]
    assert list(panel)==keys==report['order']
    groups=order(True)
    assert len(groups)==11
    for key,(m,a) in zip(keys[1:],groups[1:],strict=True):
        assert CELLS[key]==at(a,m)[0][3:-2]
        assert key.endswith(str(a))
    y=np.stack([panel[k]['safety'].astype(np.int8)+2*panel[k]['timeout'].astype(np.int8) for k in keys],axis=-1)
    result=analyze(y,slots,cool=True)
    assert result['trials']==102400 and result['slots']==37530 and result['family']==14
    for j,key in enumerate(keys):
        assert int(np.sum(y[...,j]==0))==report['totals'][key]['success']
        assert np.array_equal(y[...,j]==0,panel[key]['clean'])
    return dict(**result,source=path.name,sha=digest(path),keys=keys)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(compute(Path(sys.argv[1])),indent=2,allow_nan=False))

"""Reuse the opened wave-four records under both development labels for parity."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

from paired_development import BANKS, REF, CANDIDATES, reference, uncertainty
from paired_replay import compute, read
from test_paired_development import example, reject


def test(folder):
    base=reference(Path(__file__).with_name('confirmVariants52.json'))
    data=example(base)
    values={}
    for k in REF+('m1','m2'):
        values[k]=[read(folder/str(s),k,base['evaluations'][i],k) for i,s in enumerate(BANKS)]
    for k in CANDIDATES:
        values[k]=deepcopy(values['m'+k[1]])
    del values['m1'],values['m2']
    ys={k:np.stack([t[0]==0 for t in blocks]) for k,blocks in values.items()}
    slots=np.stack([t[2] for t in values['start']])
    gaps,sw=uncertainty(ys,slots,data['order'])
    assert sw==data['switches']
    for name in data['order']:
        assert gaps[name]==data['contrasts'][name]
    assert gaps['second_minus_first']['macro']['interval']==[0.,0.]
    data['contrasts']=gaps
    x=compute(values,data)
    assert x['quarter']==x['thin']
    assert [v['all']['net'] for v in x['quarter'].values()]==[-1,28]
    bad=deepcopy(data)
    bad['counts']['thin']['tasks'][2]+=1
    reject(lambda:compute(values,bad))
    values['b1'][0][2][0,0]+=1
    reject(lambda:compute(values,data))
    print('PAIRED_REPLAY_OK')


if __name__=='__main__':
    test(Path(sys.argv[1]))

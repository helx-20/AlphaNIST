"""How many distinct failures supply the final eight selected frames?"""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from timing_calibration import calibrated, examples, models, combined, fixed_input, LOCK
from safety_timing import START, WINDOW
from state_risk import digest


def reduce_frames(task, unsafe, left, age, raw, adjusted, tables):
    assert age[0]==0 and np.all((left[:-1]==1)==(age[1:]==0))
    assert left[-1]==1 and np.all((left>0)&(age>=0))
    launch = (age==0).cumsum()-1
    assert np.array_equal(age+left,left[age==0][launch])
    assert np.array_equal(task,task[age==0][launch]) and np.array_equal(unsafe,unsafe[age==0][launch])
    eligible = age>0
    output = {}
    for key in ('0.0025','0.01','0.05'):
        row = {}
        groups = {}
        for name, scores, data in zip(('raw','calibrated'), (raw,adjusted),tables,strict=True):
            c,h = scores.T
            for kind,values in [('safety',c),('mixture',combined(c,h)),('product',c*h)]:
                refs = data[key][kind]
                picked = []
                for j in range(5):
                    ids = np.flatnonzero(eligible&(task==j))
                    take = int(np.ceil(len(ids)*float(key)))
                    picked.extend(ids[np.argsort(-values[ids],kind='stable')[:take]])
                i = np.asarray(picked)
                soon = i[unsafe[i]&(left[i]<=WINDOW)]
                near = soon[left[soon]>1]
                last = soon[left[soon]==1]
                assert (len(i),int(unsafe[i].sum()),len(soon),len(near))==(
                        refs['selected'],refs['safety'],refs['within8'],refs['two_to_eight'])
                assert np.bincount(task[soon],minlength=5).tolist()==refs['by_task']
                sets = [set(map(int,launch[s])) for s in (soon,near,last)]
                a,b,d = sets
                assert a==b|d and len(d)==len(last)
                groups[(name,kind)] = sets
                base = groups[('raw','safety')]
                row[name+'_'+kind] = dict(frames=len(soon),starts=len(a),early=len(b),
                        terminal=len(d),both=len(b&d),gained=len(a-base[0]),lost=len(base[0]-a),
                        early_gained=len(b-base[1]),early_lost=len(base[1]-b))
        output[key] = row
    return dict(episodes=int((age==0).sum()),safety=int(unsafe[age==0].sum()),groups=output)


def generate(folder,tables):
    fit = fixed_input(tables[1])
    base,adj = [json.loads(p.read_text()) for p in tables[::2]]
    assert LOCK==adj['lock'] and base['actor']==fit['actor']==adj['actor']==START
    nets,ref,sha = models(folder)
    assert base['timing']==fit['timing']==sha and base['safety']==fit['base']
    source,unsafe,left,age,raw,task = examples(folder,nets,ref,2)
    assert source==adj['source'] and all(base[k]==v for k,v in source.items())
    fixed = calibrated(raw,fit['curves'])
    rows = [data['diagnostic']['ranking'] for data in [base,adj]]
    out = reduce_frames(task,unsafe,left,age,raw,fixed,rows)
    return dict(source=source,reports={p.name:digest(p) for p in tables},**out)


if __name__=='__main__':
    torch.set_num_threads(3)
    keys = ['timingDiagnostic53','timingCalibration53','timingFixeddiag']
    result = generate(Path(sys.argv[1]),[Path(s+'.json') for s in keys])
    with Path(sys.argv[2]).open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)

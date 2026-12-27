"""Exercise the full paired report without observed evaluations."""
from copy import deepcopy
import numpy as np
from fixed_five import TASKS,STAMP
from solo_panel import PLAN,tag
from solo_note import render,tables
from solo_stats import NAMES,analyze,ORDER


def main():
    rng=np.random.default_rng(24371)
    slots=np.broadcast_to(np.arange(4096)%1500,(5,5,4096))
    y=np.minimum(rng.integers(100,size=(*slots.shape,24)),2)
    y=2-y
    result=analyze(y,slots,100)
    result.update(plan=PLAN,manifest=STAMP,tasks=TASKS,slots=37530,replicates=5000)
    result['receipts']={}
    for m in ('solozero','solostep'):
        for n in (36,4000):
            result['receipts'][f'Renew{m.capitalize()}S74U{n}.json']=dict(
                steps=n*8192*32,potential=9,copies=0,model=m,ranks=[dict(steps=n*4096*32)]*2)
    result['totals']={}
    for i,(m,a) in enumerate(ORDER):
        z=(y[...,i]==0)
        result['totals'][tag(m,a)]=dict(success=int(z.sum()),sha=m,by_task=z.sum((0,2)).tolist(),
              safety=(y[...,i]==1).sum((0,2)).tolist(),timeout=(y[...,i]==2).sum((0,2)).tolist())
    text=render(result)
    assert 'J−J₀' in text and '纯超时变化' in text
    for k in NAMES:
        original=result['items'][k]['pp']
        result['items'][k]['pp']+=.001
        try:
            tables(result)
        except AssertionError:
            result['items'][k]['pp']=original
        else:
            raise RuntimeError(k)
    for key in ('added_split','solo_gain','manifest','trials','switches','counts','receipts'):
        trial=deepcopy(result)
        if key in ('added_split','solo_gain'):
            trial[key]=not trial[key]
        elif key=='switches':
            trial[key][0][0][0][1]+=1
        elif key=='counts':
            trial[key][0][0][0]+=1
        elif key=='receipts':
            trial[key]['RenewSolostepS74U36.json']['copies']=1
        else:
            trial[key]=0
        try:
            render(trial)
        except AssertionError:
            pass
        else:
            raise RuntimeError(key)
    print('solo rendering and 57 corruptions checked')


if __name__=='__main__':
    main()

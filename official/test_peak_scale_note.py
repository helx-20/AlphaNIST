"""Exercise the clock labels and transition checks without reading the supplemental result."""
from pathlib import Path
import json
from io import StringIO
from contextlib import redirect_stdout
import numpy as np
from peak_scale_note import KEYS,check,render


def demo():
    root=Path(__file__).resolve().parent
    a=json.loads((root/'denseScaleCheck97all.json').read_bytes())
    b=json.loads((root/'hundredPoint91.json').read_bytes())
    totals={k:d['totals'][k] for k,d in zip(KEYS[:2],[a,b],strict=True)}
    totals[KEYS[2]]=totals[KEYS[0]]
    steps={}
    def state(t):
        return np.stack([t[x] for x in ('by_task','safety','timeout')],1)
    for name in KEYS[:2]:
        v=state(totals[name])
        w=state(totals[KEYS[2]])
        y=np.zeros((5,3,3),int)
        for i in range(3):
            for j in range(3):
                y[:,i,j]=np.minimum(v[:,i],w[:,j])
                v[:,i]-=y[:,i,j]
                w[:,j]-=y[:,i,j]
        steps[name]=y.tolist()
    d=dict(order=['g78r3',KEYS[0],KEYS[2],KEYS[1]],native_model=KEYS[1],tasks=a['tasks'],slots=37530,trials=102400,
           factors=dict(zip(KEYS,[.6,1.,.6])),transitions=steps,totals=totals)
    out=StringIO()
    with redirect_stdout(out):
        render(d)
    assert out.getvalue().count('合计')==3
    steps[KEYS[1]][0][0][2]+=1
    try:
        check(d)
    except AssertionError:
        return
    raise ValueError('incorrect cross-tabulation was accepted')


if __name__=='__main__':
    demo()
    print('Rendering and inconsistent transition checks passed')

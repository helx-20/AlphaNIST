"""Synthetic seven-arm summaries. Never need an evaluation bank to test rendering."""
from contextlib import redirect_stdout
from io import StringIO
import tempfile
from pathlib import Path
import hashlib,json
import numpy as np
from dense_stage_note import CODES,COMPS,RECOVERY,AGED,N,load_panel,summary


def dump(root,file,d):
    p=root/file
    p.write_text(json.dumps(d))
    return hashlib.sha256(p.read_bytes()).hexdigest()


def totals(i):
    unsafe=[200,100,100,200,354+i]
    timeout=[10,10,10,10,28]
    return dict(safety=unsafe,timeout=timeout,success=N-sum(unsafe)-sum(timeout),
                by_task=[N//5-x-y for x,y in zip(unsafe,timeout,strict=True)])


def make(root,back):
    count=6 if back else 3
    names=CODES[:count]
    prefix='return' if back else 'dense'
    pairs=RECOVERY if back else COMPS
    groups=[(k,a) for k in names for a in AGED]
    y={('start',84):totals(0)}
    for i,k in enumerate(groups):
        y[k]=totals(i+5)
    inputs={}
    for a in AGED:
        order=['s84plain84']+[k+str(a) for k in names]
        rec=[y['start',84]]+[y[k,a] for k in names]
        f=prefix+'Point'+str(a)+'.json'
        inputs[f]=dump(root,f,dict(order=order,totals=dict(zip(order,rec,strict=True)),at=a*1000,
                      trials=N,slots=37530,target={k:False for k in names}))
    counts=np.array([[y[k][c] for k in groups] for c in ['by_task','safety','timeout']]).transpose(0,2,1)
    data={}
    ratios={}
    for l,r in pairs:
        x=np.array([y[l,a]['success']-y[r,a]['success'] for a in AGED])*100/N
        ratios[l+'_'+r]=(N-y[l,88]['success'])/(N-y[r,88]['success'])
        for a,d in zip((*AGED,'mean'),[*x,x.mean()],strict=True):
            data[f'{l}_{r}_{a}']=dict(pp=d,joint=[d-.2,d+.2],se=.1)
    doc=dict(items=data,groups=groups,family=len(data),inputs=inputs,trials=N,slots=37530,critical=2.,
             counts=counts.tolist(),end_failure_ratio=ratios,seed=97848 if back else 97084)
    end=prefix+'Full88.json'
    dump(root,end,doc)
    output=StringIO()
    with redirect_stdout(output):
        summary(*load_panel(root,prefix),prefix)
    assert '1,022' in output.getvalue() and '99.9%' in output.getvalue()
    for key in ('critical','family','seed','slots','trials','counts','groups','inputs','end_failure_ratio','items'):
        d=json.loads((root/end).read_bytes())
        if key=='counts':
            d[key][1][0][0]+=1
        elif key=='groups':
            d[key].reverse()
        elif key=='inputs':
            d[key][f]='xyz'
        elif key=='items':
            d[key][next(iter(data))]['joint'][0]-=1
        elif key=='end_failure_ratio':
            d[key][next(iter(ratios))]*=.5
        else:
            d[key]+=1
        dump(root,end,d)
        try:
            load_panel(root,prefix)
        except AssertionError:
            pass
        else:
            raise AssertionError(key)
        dump(root,end,doc)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        for kind in [False,True]:
            make(Path(d),kind)
    print('Both stage reports and 20 corruptions passed')

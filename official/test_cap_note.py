from pathlib import Path
import tempfile,json
import numpy as np
from copy import deepcopy
from cap_audit import transitions,ARMS,SEEDS,OUT
from cap_note import render,validate


def make(n):
    table=np.zeros((n,5),int)
    table[:,3]=1
    a=table.copy()
    a[::3]=[0,0,0,0,1]
    b=table.copy()
    b[1::3]=[0,1,0,1,0]
    b[::3]=[0,1,1,1,0]
    old=np.where(a[:,4],375,15)
    new=np.full(n,18)
    hits=np.zeros((n,2),int)
    hits[::2]=[18,3]
    hits[1::4]=[12,4]
    return transitions(a,b,old,new,hits)


def group(k):
    n=4096*k
    d=make(4096)
    def mult(v,m):
        if isinstance(v,dict):
            return {a:mult(x,m) for a,x in v.items()}
        if isinstance(v,list):
            return [mult(x,m) for x in v]
        return v*m
    return dict(tasks=[mult(d,k)]*5,full=mult(d,k*5))


def test():
    x=group(2)
    x['banks']=[dict(seed=s,**group(1)) for s in SEEDS]
    old_rate=np.asarray(x['tasks'][-1]['old'])/8192
    new_rate=np.asarray(x['tasks'][-1]['new'])/8192
    x['matched']=dict(raw=old_rate.tolist(),at_mix={k:(new_rate if k.startswith('new') else old_rate).tolist() for k in ('training','old350','new350','old375','new375')},train_to_standard=np.zeros((4,3)).tolist())
    d=dict(files={},gpu=1,age=73000,seeds=SEEDS,axis=OUT,terms=['standard_09','train_setting'],arms={m:x for m in ARMS},task_names=['a','b','c','d','rj45'])
    for b in x['banks']:
        b['old']=dict(record='ref')
    old=dict(records=[dict(seed=v,models={f'f76{m}73':dict(record='ref',actions=x['full']['steps'][0]//2,over_cap=1111) for m in ARMS}) for v in SEEDS])
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        (p/'focusCap73.json').write_text(json.dumps(d))
        (p/'focusPoint73.json').write_text(json.dumps(old))
        s=render(p)
        assert '375' in s and s.count('2454100')==3
        for key in ('n','changed_no_cross','table','new','old'):
            row=deepcopy(x['full'])
            row[key]=-1
            try:
                validate(row,40960)
            except (AssertionError,TypeError):
                continue
            raise AssertionError(key)


if __name__=='__main__':
    test()
    print('diagnostic report validated')

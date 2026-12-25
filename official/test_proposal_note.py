"""Test provenance with old pilot counts and inference with a variable synthetic reverse transport."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import numpy as np
from proposal_note import records,reconcile,render,CODE,PREV,PILOT,NEW,OLD
from proposal_interaction import inference


def reject(fn,*a):
    try:
        fn(*a)
    except AssertionError:
        return
    raise RuntimeError('invalid record was accepted')


def empty():
    return {k:set() for k in ('file','initial','rng')}


def test(root):
    old=json.loads((root/'capacity76pilot.json').read_bytes())
    assert old['version']==PREV
    d=deepcopy(old)
    # Re-index existing records in memory only. No collector or receipt on disk.
    d.update(original=OLD,actual=NEW,version=CODE,backward='highest')
    offset=PILOT-d['records'][0]['index']
    for u in d['records']+d['proofs']:
        u['index']+=offset
    m=np.array(d['measure'])
    d['reverse']=m[:,[1,2,3,0,0]].tolist()
    seen=empty()
    table=records(d,old,seen,True)
    reject(records,d,old,seen,True)
    assert table.shape==(4,22)
    for k,v in [('actual',OLD),('backward','mixed'),('original',NEW),('version',PREV),('decision','stale'),
                ('trial','changed'),('time',0),('early',32)]:
        z=deepcopy(d)
        if k=='time':
            z['times'][0]+=1
        else:
            z[k]=v
        reject(records,z,old,empty(),True)
    z=deepcopy(d)
    z['reverse'][1][3]*=1.03
    reject(records,z,old,empty(),True)
    z=deepcopy(d)
    z['measure'][0][10]*=.95
    reject(records,z,old,empty(),True)
    rng=np.random.default_rng(8741)
    a=np.tile(m,(72,1))
    b=np.tile(table,(72,1))
    a[:,1:4]*=rng.uniform(.9,1.1,(288,3))
    b[:,1:4]*=rng.uniform(.9,1.1,(288,3))
    b[:,5:17]*=rng.uniform(.9,1.1,(288,12))
    b[:,17:20]*=rng.uniform(.9,1.1,(288,3))
    x=inference(a,b)
    assert x['defined']
    reconcile(a,b,x)
    s=render(old,dict(d,stats=x))
    assert '24 项同时' in s and '上限 16 时换表' in s and '反算旧表减旧表实测' in s
    z=deepcopy(x)
    z['rows']['interaction16']['raw']['value']*=.95
    reject(reconcile,a,b,z)
    invalid=dict(defined=False)
    assert '不作判断' in render(old,dict(d,stats=invalid))
    print('pilot identity, crossed contrasts, degenerate report and bad records passed')


if __name__=='__main__':
    test(Path(sys.argv[1]))

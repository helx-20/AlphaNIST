"""Check initial controls and paired lifetimes in all of the recorded zero-width groups."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from action_samples import NAMES,PANEL,MODES,SOURCE,ACTOR,TABLE,read,digest

COLUMNS=('n','ab','ac','bc','a_failed','b_failed','c_failed','diff_mu','diff_sd','diff_action',
         'flip_with_equal_action','common_steps','end_step_diff','both_success_steps_differ',
         'flip_by_1','flip_by_8','flip_by_32','flip_by_64','end_delta_by_1','end_delta_by_8',
         'end_delta_by_32','end_delta_by_64','end_delta_by_128','end_delta_by_350')


def check(z):
    get=lambda k:torch.cat([a[k] for a in z['events']])
    mask=get('width')==0
    take=lambda k:get(k)[mask]
    task=take('task')
    s=z['steps'][mask]
    common=z['shared'][mask]
    t=s[:,:2].amin(1)
    assert (t>0).all() and torch.equal(common[:,0],t) and (common[:,1]==0).all()
    a,b,c=(z['outcome'][mask]==0).T
    mu,sd,eps,act=[take(k) for k in ('mu','sd','eps','act')]
    assert torch.equal(eps[:,0],eps[:,1]) and torch.isfinite(act).all()
    torch.testing.assert_close(act,mu+eps*sd,atol=1.e-6,rtol=1.e-6)
    errors=[(v[:,0]-v[:,1]).abs().amax(1) for v in (mu,sd,act)]
    delta=s[:,0]!=s[:,1]
    flip=a!=b
    data=[torch.ones_like(a),flip,a!=c,b!=c,~a,~b,~c,*(e!=0 for e in errors),
          flip&(errors[2]==0),t,delta,a&b&delta,
          *(flip&(t<=cut) for cut in (1,8,32,64)),
          *(delta&(t<=cut) for cut in (1,8,32,64,128,350))]
    assert len(data)==len(COLUMNS) and (0<=task).all() and (task<5).all()
    count=torch.zeros((5,len(data)),dtype=torch.long)
    count.index_add_(0,task.long(),torch.stack(data,1).long())
    return count,np.array([float(e.max()) if len(e) else 0. for e in errors])


def analyze(jobs,source):
    d=json.loads(source.read_bytes())
    assert (d['kind'],d['source'],d['actor'],d['table'])==('probe',SOURCE,ACTOR,TABLE)
    assert len(d['blocks'])==384
    blocks=[]
    for j,row in enumerate(d['blocks']):
        i=row['index']
        assert i==30100+j and row['mode']==MODES[j%4]
        base=jobs/('Act85v1'+NAMES[j//96])/PANEL
        tables=[]
        for rank,(stamp,sha,n) in enumerate(row['raw']):
            meta=base/f'block-{i}-{rank}.json'
            assert digest(meta)==stamp and json.loads(meta.read_bytes())['file']==sha
            z=read(base/f'fit-{i}-{rank}.pt',sha)
            assert len(z['steps'])==n
            tables.append(check(z))
        assert len(tables)==2
        (x,f),(y,g)=tables
        assert torch.equal((x+y)[:,:7],torch.tensor(row['sums'][0],dtype=torch.long)[:,:7])
        blocks.append(dict(index=i,mode=row['mode'],counts=(x+y).tolist(),max_abs=np.maximum(f,g).tolist()))
    return dict(source=digest(source),actor=ACTOR,table=TABLE,columns=COLUMNS,blocks=blocks)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(analyze(Path(sys.argv[1]),Path('probeSamples85.json')),separators=(',',':'),allow_nan=False))

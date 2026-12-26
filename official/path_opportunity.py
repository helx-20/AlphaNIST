"""Separate opportunities, start geometry, and competing failures before reading a warning as a forecast."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from path_geometry import coordinates,XY,TILT,DEPTH
from path_trajectory import one,digest,TASKS,ACTOR
from path_approach import trace,danger
from path_approach_report import ALT,STAMP

REASONS=('no_second_frame','never_near','below_double_limit','off_axis_no_crossing','alarm')
STAGES=('inside_aligned','inside_off_axis','above_or_outside')
OUTCOMES=('success','timeout','safety')


def group(t,offsets,task):
    lengths=np.diff(offsets)
    d,z,u=coordinates(t[:,28:35])
    depth=np.repeat(DEPTH[task],lengths)
    inside=(z<=0.)&(z>=-depth)&(d<=depth)
    aligned=(d<XY)&(u<TILT)
    init=np.select([inside&aligned,inside],[0,1],default=2)[offsets[:-1]]
    near=(d<=depth)&(np.abs(z)<=depth)
    danger_zone=danger(d,z,u,depth)
    # The alarm requires two consecutive observations. Start poses cannot trigger it.
    near[offsets[:-1]]=False
    danger_zone[offsets[:-1]]=False
    opportunity=np.logical_or.reduceat(near,offsets[:-1])
    dangerous=np.logical_or.reduceat(danger_zone,offsets[:-1])
    hit=trace(t,offsets,task)
    assert ((hit<0)|(dangerous&opportunity)).all()
    why=np.select([lengths==1,~opportunity,~dangerous,hit<0],[0,1,2,3],default=4)
    assert np.array_equal(why==4,hit>=0)
    return init,why,hit


def compare(x):
    slot,task,t,code,init,why,hit=x.T
    a=why==4
    n=np.bincount(slot)
    f=np.bincount(slot,weights=code>0)
    ok=code==0
    s=np.bincount(slot,weights=ok)
    h=np.bincount(slot,weights=a&ok)
    # These quantities use labels only after computing the geometry flags.
    mixed=(h>0)&(h<s)
    any_success=s>=2
    assert (n==s+f).all()
    out={}
    for name,mask in [('all',np.ones(len(x),bool)),*((v,task==i) for i,v in enumerate(TASKS))]:
        ix=np.unique(slot[mask])
        grid=np.bincount((init*15+why*3+code)[mask],minlength=45).reshape(3,5,3)
        rate=[]
        for start in range(3):
            vals=[]
            for marked in (False,True):
                loc=slot[mask&(init==start)&ok&(a==marked)]
                eligible=loc[n[loc]>1]
                vals.append([len(loc),len(eligible),float((f[eligible]/(n[eligible]-1)).sum())])
            rate.append(vals)
        uniq=np.zeros((2,2),int)
        for j,g in enumerate((~a,a)):
            z=mask&ok&g&any_success[slot]
            uniq[j]=[z.sum(),mixed[slot[z]].sum()]
        out[name]=dict(counts=grid.tolist(),difficulty=rate,success_episodes=uniq.tolist(),
                       repeat_success_slots=int(any_success[ix].sum()),mixed_slots=int(mixed[ix].sum()),
                       all_marked=int((any_success[ix]&(s[ix]==h[ix])).sum()),
                       none_marked=int((any_success[ix]&(h[ix]==0)).sum()),
                       marked_fail_in_last8=int((mask&~ok&a&(t-hit<8)).sum()),
                       marked_success_in_last8=int((mask&ok&a&(t-hit<8)).sum()))
    return out


def run(root,reference):
    stamp=digest(reference)
    ref=json.loads(reference.read_bytes())
    path=root/'rollouts'/ALT
    assert digest(path/'index.json')==STAMP
    z=json.loads((path/'index.json').read_bytes())
    cells=torch.load(path/'bank.pt',weights_only=True,map_location='cpu')['cells'].numpy()
    assert digest(path/'bank.pt')==z['bank']==ref['sources'][ALT]['bank']
    xx=[]
    for r in z['trials']:
        p=path/f"batch-{r['seed']}.pt"
        assert digest(p)==ref['sources'][ALT]['inputs'][p.name]
        x,_=one(p,r,z['bank'],cells)
        q=torch.load(p,weights_only=True,map_location='cpu')
        fields=group(q['policy'].numpy(),q['offsets'].numpy(),x[:,1])
        xx.append(np.column_stack((x[:,:4],*fields)))
    data=compare(np.concatenate(xx))
    for k,v in data.items():
        raw=np.asarray(v['counts']).sum(0)
        r=(ref['overall'] if k=='all' else ref['by_task'][k])['approach']
        for j,t in enumerate([raw[:4].sum(0),raw[4]]):
            assert t.tolist()==[r[j][a] for a in OUTCOMES]
            assert sum(i[j][1] for i in v['difficulty'])==r[j]['repeats']
            np.testing.assert_allclose(sum(i[j][2] for i in v['difficulty']),r[j]['sum_other_failed'])
        assert v['mixed_slots']+v['all_marked']+v['none_marked']==v['repeat_success_slots']
    return dict(actor=ACTOR,reference=stamp,stages=STAGES,opportunity=REASONS,
                outcomes=OUTCOMES,summary=data)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),Path('pathApproach86.json')),indent=1,allow_nan=False))

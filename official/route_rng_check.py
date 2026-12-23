"""Two same-card checks on the first development table. Never write to threshold inputs."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import route_evidence
import route_run
from route_policy import Router as Base
from route_selection import same
from route_pilot import contrast
from state_risk import digest,load

KEY='poolplain55'
SEED=2458000
CASES={'old':('step',1.,0),'initial':('start',.05,1)}
original=route_run.directory


def check_path(root,name,mode,level,seed):
    assert name==KEY and seed==SEED
    assert (mode,level) in [v[:2] for v in CASES.values()]
    return root/'route64repeat'/original(root,name,mode,level,seed).relative_to(root/'route64')


def state():
    x=torch.cuda.get_rng_state(0)
    assert x.ndim==1 and x.dtype==torch.uint8
    return x


class Router(Base):
    def forward(self,t,obs):
        if t==0:
            self.track=[]
        assert len(self.track)==t
        before=state()
        out=super().forward(t,obs)
        after=state()
        self.track.append(torch.stack((before,after)))
        return out

    def save(self,path,keep,length):
        out=super().save(path,keep,length)
        states=torch.stack(self.track)
        assert states.shape[:2]==(375,2)
        dst=path.with_name('rng-'+path.name)
        with dst.open('xb') as f:
            torch.save(dict(states=states),f)
        print('ROUTE_STATE',dst.name,digest(dst),flush=True)
        return out


def check_pair(left,right):
    i,j=same(left,right)
    a=left[1]
    b=right[1]
    assert len(i)==len(j)==20480
    d=contrast(a['y'][i],b['y'][j])
    assert np.array_equal(a['trace']['initial_new'][i],b['trace']['initial_new'][j])
    return dict(**d,category_changed=int((a['y'][i]!=b['y'][j]).sum()),
                length_changed=int((a['length'][i]!=b['length'][j]).sum()))


def same_state(x,y):
    assert x.shape==y.shape and x.ndim==3 and x.shape[0:2]==(375,2)
    assert x.dtype==y.dtype==np.uint8 and x.shape[-1]>0
    same=(x==y).all(-1)
    assert (same[:,0]==same[:,1]).all() and same[0].all()
    first=np.flatnonzero(~same[:,0])
    return dict(equal=int(same[:,0].sum()),first_different=(int(first[0]+1) if len(first) else None),
                equal_actions=same[:,0])


def gather(root,case):
    mode,level,gpu=CASES[case]
    loc=check_path(root,KEY,mode,level,SEED)
    existing=route_evidence.read(root,KEY,mode,level,SEED)
    with patch.object(route_evidence,'directory',check_path):
        replay=route_evidence.read(root,KEY,mode,level,SEED)
    a,b=existing[0],replay[0]
    assert b['spec']==dict(a['spec'],repeat=digest(Path(__file__)),card=gpu)
    assert a['record']!=b['record'] and a['initial']==b['initial']
    path=Path(f'g63gaterng{case}-0.log')
    if path.is_file():
        log=path.read_text().splitlines()
        assert [s for s in log if s.startswith('ROUTE_CHECK ')]==[f'ROUTE_CHECK {case} {gpu} {SEED}']
        assert sum(s.startswith('EVAL_DONE ') for s in log)==8
    else:
        raise FileNotFoundError(path)
    states=[]
    proofs=[]
    for i in range(8):
        f=loc/f'rng-gate-{SEED+i}.pt'
        sha=digest(f)
        assert log.count(f'ROUTE_STATE {f.name} {sha}')==1
        proofs.append(sha)
        raw=load(f)['states'].numpy()
        same_state(raw,raw)
        states.append(raw)
    r=np.stack(states)
    assert ((r[:, :, 0]!=r[:, :, 1]).any(-1)).all()
    between=(r[:,1:,0]!=r[:,:-1,1]).any(-1)
    record=dict(case=case,mode=mode,level=level,card=gpu,source=a['record'],replay=b['record'],
                old_count=a['success'],repeated_count=b['success'],comparison=check_pair(existing,replay),
                states=proofs,between_action_changes=between.sum(1).tolist(),log=digest(path))
    return record,r,replay


def run(root):
    a,x,old=gather(root,'old')
    b,y,mix=gather(root,'initial')
    same(old,mix)
    rows=[]
    for j,(u,v) in enumerate(zip(x,y,strict=True)):
        evidence=same_state(u,v)
        equal=evidence.pop('equal_actions')
        def lengths(data):
            return data[1]['length'][j*2560:(j+1)*2560]
        old_length=lengths(old)
        new_length=lengths(mix)
        first=int(min(old_length.min(),new_length.min()))
        common=np.minimum(old_length,new_length)
        rows.append(dict(seed=SEED+j,first_terminal=first,
                         common_actions=int(common.sum()),same_rng_active=int(equal.cumsum()[common-1].sum()),
                         **evidence))
    return dict(seed=SEED,old=a,initial=b,cross=rows,common_spec=digest(Path(__file__)))


if __name__=='__main__':
    root=Path(sys.argv[1])
    case=sys.argv[2]
    if sys.argv[3]=='launch':
        mode,level,gpu=CASES[case]
        assert len(sys.argv)==5 and int(sys.argv[4])==gpu
        print('ROUTE_CHECK',case,gpu,SEED,flush=True)
        with patch.object(route_run,'directory',check_path):
            alternate,risk_file,spec=route_run.prepare(root,KEY,mode,level,SEED)
        spec.update(repeat=digest(Path(__file__)),card=gpu)
        sys.argv=sys.argv[:1]
        exec(route_run.build(Path(__file__).with_name('evaluate.py')),globals())
    elif sys.argv[3]=='verify':
        torch.set_num_threads(2)
        info=gather(root,case)[0]
        print('GATE_VERIFIED',case,info['replay'],info['repeated_count'])
    else:
        torch.set_num_threads(2)
        assert case=='both' and sys.argv[3]=='report'
        print(json.dumps(run(root),indent=2,allow_nan=False))

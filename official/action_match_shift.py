"""Describe observed state mismatches by exposure. No post-reset observation is used."""
import sys
import json
from pathlib import Path

import torch
import numpy as np

from action_match import PAIRS
from action_match_check import check,analyze,summarize
from action_samples import PANEL,read,digest


def panel(x,select,j):
    state=x['state'][select,:,j,:]
    act=x['actions'][select,:,j,:]
    live=x['alive'][select]
    n=len(live)
    # The first four fields are positions of the held and fixed parts, q and dq.
    # Neither their equality nor copied warm-start fields imply equality of all physics.
    diff=(state[:,:,:4]!=0.).any(2)
    t=(diff & live).any(1)
    tick=np.where(t,(diff & live).argmax(1),9)
    before=diff[:,0]
    after=np.where(~live[:,1],2,diff[:,1].astype(int))
    counts=np.bincount(before.astype(int)*3+after,minlength=6).reshape(2,3)
    assert int(counts.sum())==n and counts[:,2].sum()==n-live[:,1].sum()
    fine=[]
    for prior in (False,True):
        m=(before==prior)&live[:,1]
        assert (state[:,0,4:]==0).all()
        fine.append(dict(alive=int(m.sum()),held=summarize(state[m,1,0]),
                         cloud=summarize(state[m,1,6]),vel=summarize(state[m,1,3]),
                         mean2=summarize(act[m,1,0]),action2=summarize(act[m,1,1])))
    # Use the *same* survivors to compare early and late numerical error magnitudes.
    base=live[:,8]
    fixed={}
    for f,k in (('held',0),('vel',3),('policy',5),('cloud',6)):
        fixed[f]=[summarize(state[base,i,k]) for i in (0,1,4,8)]
    fixed['action']=[summarize(act[base,i,1]) for i in (0,1,3,7)]
    fixed['mean']=[summarize(act[base,i,0]) for i in (0,1,3,7)]
    return dict(n=n,initial_by_next=counts.tolist(),given_start=fine,
                first_nonzero=np.bincount(tick,minlength=10).tolist(),
                remaining=int(base.sum()),fixed=fixed)


def run(home,path):
    z=json.loads(path.read_bytes())
    tag=z['tag']
    assert len(z['proofs'])==32 and 'Formal' in tag
    folder=home/tag/PANEL
    rows=[]
    for i,rank,h,f,n,last in z['proofs']:
        hdr=folder/f'block-{i}-{rank}.json'
        assert digest(hdr)==h and json.loads(hdr.read_bytes())['file']==f
        r=read(folder/f'fit-{i}-{rank}.pt',f)
        check(r)
        assert len(r['alive'])==n and r['alive'][:,8].sum()==last
        rows.append(r)
    x={k:torch.cat([r[k] for r in rows]).numpy() for k in rows[0]}
    assert analyze(x)==z['arms']
    ans={}
    for name,m in [('same_action',~x['shared']),('same_noise',x['shared'])]:
        ans[name]={p:panel(x,m,j) for j,p in enumerate(PAIRS)}
        assert all(s['n']==z['arms'][name]['n'] for s in ans[name].values())
    return dict(tag=tag,source=digest(path),actor=z['actor'],table=z['table'],code=z['source'],
                state_steps=[0,1,4,8],action_steps=[1,2,4,8],arms=ans)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),separators=(',',':'),allow_nan=False))

"""Audit first-step and eight-step divergence in a separate clone check."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from action_match import COLUMNS,PAIRS,PIN
from action_samples import ACTOR,TABLE,NETS,RISK,HEAD,PANEL,digest,read


def check(z):
    n=len(z['task'])
    assert set(z)=={'task','shared','ix','origins','alive','state','actions'}
    assert n>0 and z['task'].shape==z['shared'].shape==(n,)
    assert z['alive'].dtype==z['shared'].dtype==torch.bool
    assert z['origins'].shape==(n,3,3) and z['ix'].shape==(n,3)
    assert z['state'].shape==(n,9,3,len(COLUMNS)) and z['actions'].shape==(n,8,3,2)
    assert z['alive'].shape==(n,9)
    assert (z['task']>=0).all() and (z['task']<5).all()
    assert (z['ix']>=0).all() and (z['ix']<4096).all()
    assert z['ix'][:,1:].unique().numel()==n*2
    assert not torch.isin(z['ix'][:,0].contiguous(),z['ix'][:,1:].reshape(-1)).any()
    assert z['origins'].isfinite().all()
    for name in ('state','actions'):
        assert (z[name]>=0).all() and z[name].isfinite().all()
    live=z['alive']
    assert live[:,0].all() and not (live[:,1:] & ~live[:,:-1]).any()
    assert (z['state'][:,0,:,4:]==0).all()
    assert (z['actions'][(~z['shared'])[:,None]&live[:,:-1]][:,:,1]==0).all()
    assert (z['actions'][:,0,:,0]<=1.e-5).all()


def summarize(x):
    if not len(x):
        return None
    return [int(len(x)),int(np.count_nonzero(x)),*[float(v) for v in np.quantile(x,[.5,.95,1.])]]


def subset(d,select):
    ok=d['alive'][select]
    s=d['state'][select]
    a=d['actions'][select]
    tables={}
    for j,pair in enumerate(PAIRS):
        t={}
        for name,y,m in (('state',s,ok),('actions',a,ok[:,:-1])):
            cols=COLUMNS if name=='state' else ('mean','action')
            for k,c in enumerate(cols):
                t[c]=[summarize(y[m[:,i],i,j,k]) for i in range(m.shape[1])]
        tables[pair]=t
    return dict(n=int(select.sum()),live=ok.sum(0).tolist(),pairs=tables)


def analyze(d):
    out={}
    for arm,sel in [('same_action',~d['shared']),('same_noise',d['shared'])]:
        out[arm]=subset(d,sel)
        out[arm]['task_n']=np.bincount(d['task'][sel],minlength=5).tolist()
    return out


def inspect(folder,tag):
    pilot=tag.startswith('Match85Pilot')
    assert tag.startswith(('Match85Pilot','Match85Formal'))
    start,count=(31310,2) if pilot else (31400,16)
    base=folder/tag
    log=Path(tag+'.log')
    text=log.read_text()
    assert Path(tag+'.out').read_text().splitlines()[-1]=='DONE'
    assert text.count('FROZEN_END')==2 and text.count('FROZEN_BLOCK')==count*2
    assert 'Traceback' not in text and 'SOLVER_FAULT' not in text
    assert digest(base/'code/action_probe.py')==PIN
    code=digest(base/'code/action_match.py')
    assert digest(Path(__file__).with_name('action_match.py'))==code
    rows=[]
    proofs=[]
    for i in range(start,start+count):
        for rank in (0,1):
            hdr=base/PANEL/f'block-{i}-{rank}.json'
            meta=json.loads(hdr.read_bytes())
            assert (meta['actor'],meta['table'],meta['risk'],meta['nets'],meta['head'])==(ACTOR,TABLE,RISK,NETS,HEAD)
            assert meta['mode']=='middle' and meta['solver']==0 and (i,rank)==(meta['index'],meta['rank'])
            z=read(base/PANEL/f'fit-{i}-{rank}.pt',meta['file'])
            check(z)
            n=meta['n']
            alive=int(z['alive'][:,-1].sum())
            assert len(z['task'])==n and text.count(f'FROZEN_BLOCK {rank} {i} middle {n} {alive} ')==1
            rows.append(z)
            proofs.append((i,rank,digest(hdr),meta['file'],n,alive))
    assert len(set(p[3] for p in proofs))==count*2
    d={k:torch.cat([r[k] for r in rows]).numpy() for k in rows[0]}
    return dict(actor=ACTOR,table=TABLE,tag=tag,source=code,probe=PIN,log=digest(log),proofs=proofs,
                fields=['n','nonzero','median','p95','maximum'],arms=analyze(d))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(inspect(Path(sys.argv[1]),sys.argv[2]),separators=(',',':'),allow_nan=False))

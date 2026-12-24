"""Frozen post-fork residual pairing. No action selection, no PPO update."""
import sys
from pathlib import Path
import json
import numpy as np
import torch

from cycle_analysis import HEAD
from cycle_fit import PREFIX,read
from fork_fit import PIN
from fork_head_report import CODE,check_panel
from freeze_report import sha

BASE='92106e930595e37be272a44ba4641b034da984e1934691cb51c0a77019846d45'
CUTS=(.01,.03,.10,.30)
TERMS=('count','sum_w2','cross','second','weighted_cross','weighted_second')


def iterate(root,proof,centers):
    assert sha(proof)==BASE and sha(centers)==PIN
    prev=json.loads(proof.read_bytes())
    assert prev['source']==CODE and prev['fit']==PIN
    tables=torch.load(centers,weights_only=True,map_location='cpu')['tables']
    assert [(r['index'],r['rank']) for r in prev['raw']]==[(i,j) for i in range(4000,4064) for j in range(2)]
    for r in prev['raw']:
        i,j=r['index'],r['rank']
        job=root/('FzJudge'+('First' if i<4032 else 'Second')+'fz10')
        folder=job/PREFIX
        assert sha(job/'freeze.sha')==CODE
        row,h=read(folder,i,j,'judge')
        file=folder/f'fit-{i}-{j}.pt'
        assert h==r['sha'] and sha(file)==r['file']==row['file']
        info=torch.load(file,weights_only=True,map_location='cpu')
        _,x=check_panel(row,info,tables,False)
        assert info['adv'].shape==(len(x),2) and info['actions'].shape==(len(x),2,8)
        assert torch.isfinite(info['adv']).all() and torch.isfinite(info['actions']).all()
        assert all(torch.isfinite(a).all() and torch.allclose(a[:,0],a[:,1],atol=1.e-5,rtol=0.)
                   for a in info['dist'])
        assert len(info['dist'])==2 and (info['dist'][1]>0).all()
        yield i,j,x,info


def residual(a,w):
    assert a.shape==(len(w),2) and (w>0).all()
    x=a[:,0]*a[:,1]
    u=(a**2).mean(1)
    np.testing.assert_allclose(u-x,(a[:,0]-a[:,1])**2/2,rtol=2.e-10,atol=1.e-12)
    return np.stack((np.ones(len(w)),w**2,x,u,x*w**2,u*w**2),axis=1)


def view(z):
    assert z.ndim==2 and z.shape[1]==6
    t=z.sum(0)
    r=dict(zip(TERMS,t.tolist(),strict=True))
    r['count']=int(t[0])
    if t[3]>0:
        assert -1-1.e-12<=t[2]/t[3]<=1+1.e-12 and -1-1.e-12<=t[4]/t[5]<=1+1.e-12
        r.update(raw=float(t[2]/t[3]),weighted=float(t[4]/t[5]))
    return r


def run(root,proof,centers):
    parts=[]
    for i,j,x,b in iterate(root,proof,centers):
        adv=b['adv'].double().numpy()
        use=x[:,8:12]
        age=i%4
        task=x[:,2]
        risk=np.searchsorted(CUTS,b['p'].numpy(),side='right')
        parts.append(np.c_[use,task,risk,np.full(len(x),age),residual(adv,x[:,3])])
    m=np.concatenate(parts)
    out={}
    for i,k in enumerate(HEAD):
        a=m[m[:,i]==1]
        z=a[:,7:]
        r=view(z)
        assert r['count']==3072
        groups=dict(all=r)
        for at,col,n in [('task',4,5),('band',5,len(CUTS)+1),('age',6,4)]:
            groups[at]=[view(z[a[:,col]==j]) for j in range(n)]
            assert sum(x['count'] for x in groups[at])==r['count']
        out[k]=groups
    return dict(frozen=BASE,cuts=list(CUTS),age=[32,64,96,128],arms=out)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))

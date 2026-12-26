"""Additive accounting only. Keep the original batch totals, arms, and bootstrap unchanged."""
from failure_read import Observe,setup,run,TRIAL,sha,CLASSES
import json
import sys
import torch
import numpy as np
from pathlib import Path


def parts(g,u,n,slot,code,v):
    assert g.shape==u.shape and slot.shape==code.shape==(len(v),)
    assert v.shape==(len(code),2) and np.isfinite(v).all()
    assert ((code>=0)&(code<3)).all() and (u>0.).all()
    assert ((slot>=0)&(slot<len(g))).all() and ((g>=0)&(g<n)).all()
    out=np.zeros((n+1,3,2))
    np.add.at(out,(g[slot],code),v/u[slot,None])
    np.add.at(out[-1],code,v)
    return out


class Replay(Observe):
    def __init__(self,*args):
        super().__init__(*args)
        self.by_class=[]
        self.left=None

    def add(self,r,z,j,q):
        super().add(r,z,j,q)
        ref=z['reference']
        a=self.groups
        v=parts(a.g,a.u,a.n,ref['slot'].numpy(),z['failure']['code'].numpy(),ref['values'].numpy())
        if r['rank']==0:
            assert self.left is None
            self.left=v
        else:
            assert r['rank']==1 and self.left is not None
            self.by_class.append(self.left+v)
            self.left=None


def cross(a,obs):
    ref=np.array(obs['grouped']['values'])
    counts=np.array([b['counts'] for b in obs['rows']])
    assert a.shape==(*ref.shape[:2],3,2) and ref.shape[2]==8
    np.testing.assert_allclose(a.sum(2),ref[:,:,[4,5]],rtol=1.e-10,atol=1.e-7)
    np.testing.assert_allclose(a[:,-1],counts[:,:,[11,12]],rtol=1.e-10,atol=1.e-7)


def collect(jobs,root,work,sig):
    file=work/'failureslot81formal.json'
    assert sha(file)==sig
    d=json.loads(file.read_bytes())
    parent=work/'mirrorslot76formal.json'
    mirror=json.loads(parent.read_bytes())
    assert sha(parent)==d['mirror']
    obs=Replay(work,'slot',mirror['trial'],setup(jobs,work))
    got=run(jobs,root,work,'formal',TRIAL,transport=obs)
    assert json.loads(json.dumps(got,allow_nan=False))==mirror and sha(parent)==d['mirror']
    assert json.loads(json.dumps(obs.join(got,'formal',d['mirror']),allow_nan=False))==d
    assert sha(file)==sig and obs.left is None and len(obs.by_class)==96
    a=np.stack(obs.by_class)
    cross(a,d)
    return dict(source=sig,classes=CLASSES,measures=['raw','adam'],values=a.tolist())


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(collect(*map(Path,sys.argv[1:4]),sys.argv[4]),allow_nan=False,separators=(',',':')))

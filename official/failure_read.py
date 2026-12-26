"""Rebuild the mirror report and add endpoint, binary and gradient observations."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from failure_bits import identify,binary,incidence
from failure_group import Grouped
from failure_means import Cross,FIELDS,CLASSES,energy,uniform
from mirror_table_read import Reset,TRIAL,CODE
from mirror_report import run,CENTER,sha
from whole_adam import extract,POLICY,DIM

COLUMNS=('anti_steps','anti_gain','iid_steps','iid_gain','only_A','only_B','only_C','anti_incidence','iid_incidence')
CENTER_FILE='streamCenter76fz20-run.pt'


def setup(jobs,work):
    file,=list((jobs/'SearchGrowplainS72U5000/logs/rsl_rl/nist').glob('*/model_72000.pt'))
    assert sha(file)==POLICY and sha(work/CENTER_FILE)==CENTER
    ckpt=torch.load(file,map_location='cpu',weights_only=True)
    state=extract(ckpt)
    scale=1./((state.v*state.b2/(1.-state.b2**(state.step+1))).sqrt()+state.eps)
    a,b=torch.load(work/CENTER_FILE,map_location='cpu',weights_only=True)['centers']
    assert sha(file)==POLICY and sha(work/CENTER_FILE)==CENTER
    assert a.shape==b.shape==scale.shape==(DIM,)
    return Cross(scale.numpy(),a.numpy(),b.numpy())


class Observe(Reset):
    def __init__(self,work,kind,prior,means):
        super().__init__(work,kind,prior)
        self.by_block=[]
        self.means=means
        self.groups=Grouped()
        self.pending=None

    def add(self,r,z,j,q):
        super().add(r,z,j,q)
        result,w,overlap,pool=identify(z,j,q)
        self.groups.add(r,z,j,self.law)
        assert pool[:,0].sum()==q['denominator']
        rec=z['reference']
        a=z['failure']
        vec=a['vectors'].numpy()
        u=uniform(result,rec['slot'].numpy(),rec['steps'].numpy(),rec['weight'].numpy(),self.law.q)
        table=energy(result,rec['steps'].numpy(),rec['weight'].numpy(),a['norm'].numpy(),
                     rec['values'].numpy(),vec)
        gain=np.r_[binary(q['outcome'],q['steps'],w),incidence(q['outcome'])]
        np.testing.assert_allclose(q['base'],table.sum(0)[[0,1,11,12]],atol=1.e-7,rtol=1.e-10)
        if r['rank']==0:
            assert self.pending is None
            self.pending=r['index'],table,vec,gain,overlap,pool,u
        else:
            assert r['rank']==1
            index,left,v,g,o,p,prev=self.pending
            assert index==r['index']
            self.pending=None
            table+=left
            self.means.add(v+vec,table)
            self.by_block.append(dict(index=index,counts=table.tolist(),binary=(gain+g).tolist(),
                                      pool=(p+pool).tolist(),overlap=o+overlap,uniform=(prev+u).tolist()))

    def join(self,record,mode,receipt):
        assert len(self.by_block)==record['count'] and self.pending is None
        assert [b['index'] for b in self.by_block]==[r['index'] for r in record['records'][::2]]
        x=np.asarray(record['measure'])
        counts=np.asarray([b['counts'] for b in self.by_block])
        shots=np.asarray([b['binary'] for b in self.by_block])
        np.testing.assert_allclose(counts.sum(1)[:,[0,1,11,12]],x[:,:4],atol=1.e-6,rtol=1.e-10)
        np.testing.assert_array_equal(shots[:,[0,2]],x[:,[5,8]])
        ua=np.array([b['uniform'] for b in self.by_block])
        np.testing.assert_allclose(ua[:,:2],np.array(record['uniform'])[:,[0,3]],rtol=1.e-12)
        cross=self.means.finish()
        assert cross['roots']==record['detail']['reference']
        np.testing.assert_allclose(counts[:,:,3].sum(0),cross['weighted_steps'],rtol=1.e-11)
        return dict(mode=mode,table=self.kind,mirror=receipt,version=CODE,policy=POLICY,center=CENTER,
                    labels=CLASSES,fields=FIELDS,columns=COLUMNS,pool_fields=['n','steps','w','w2'],
                    uniform_fields=['step','mass','fails','squared'],rows=self.by_block,cross=cross,grouped=self.groups.finish(self.by_block))


def read(jobs,root,work,kind,mode,prior,sig):
    assert mode in ('formal','pilot') and kind in ('ten','slot')
    parent=work/f'mirror{kind}76{mode}.json'
    assert sha(parent)==sig
    observer=Observe(work,kind,prior,setup(jobs,work))
    got=run(jobs,root,work,mode,TRIAL,transport=observer)
    assert sha(parent)==sig and json.loads(json.dumps(got,allow_nan=False))==json.loads(parent.read_bytes())
    return observer.join(got,mode,sig)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(read(*map(Path,sys.argv[1:4]),*sys.argv[4:]),allow_nan=False,indent=1))

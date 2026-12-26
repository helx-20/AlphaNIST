"""Sufficient sums for transport between ordinary (non-forked) proposals."""
import numpy as np
from failure_bits import EndIndex
from failure_law import partition
from proposal_draw import stamp

NAMES=('starts','time','failure','reference','raw','adam','hit','mass')


def pack(g,u,pool,ref,n):
    slot,t,w,f=pool
    pick,v=ref
    assert g.shape==u.shape and min(u)>0.
    assert slot.shape==t.shape==w.shape==f.shape and v.shape==(len(pick),2)
    assert f.dtype==np.bool_ and t.min()>0 and t.max()<=350 and w.min()>0.
    assert min(slot.min(),pick.min())>=0 and max(slot.max(),pick.max())<len(g)
    a,b=g[slot],g[pick]
    x,y=u[slot],u[pick]
    vals=(np.ones(len(a)),x*t,w*w*f/x,np.ones(len(b)),v[:,0]/y,v[:,1]/y,x*f,w*f)
    out=np.stack([np.bincount(group,weights=col,minlength=n)
                  for group,col in zip((a,a,a,b,b,b,a,a),vals,strict=True)],axis=-1)
    assert out.shape==(n,len(NAMES)) and np.isfinite(out).all()
    return out


class Grouped:
    def __init__(self):
        self.info=None
        self.last=None
        self.by_block=[]

    def init(self,law,task):
        h=law.q
        old,q0=law.tables['original'],law.tables['deciles']
        g,r,l,labels=partition(old,q0,task)
        assert len(g)==262144 and len(r)==30
        assert all(abs(x.sum()-1.)<1.e-11 for x in (old,q0,h))
        self.info=dict(names=NAMES,base=stamp(q0),actual=stamp(h),index=stamp(g),
                       labels=labels.tolist(),n=np.bincount(g).tolist(),
                       mass=r.tolist(),lower=l.tolist(),task_n=np.bincount(task).tolist())
        self.g,self.u,self.n=g,q0/h,len(r)
        self.ones=np.ones_like(h)
        self.zero=np.zeros_like(g)
        self.tasks=task

    def add(self,r,z,j,law):
        if self.info is None:
            self.init(law,j.task)
        assert stamp(law.q)==self.info['actual']
        np.testing.assert_array_equal(j.task,self.tasks)
        mask=j.window&j.on_pool
        slot=j.slot[mask]
        steps=j.clocks(mask)
        a=z['failure']
        end=EndIndex(a['end'].numpy(),a['bits'].numpy(),z['resets'].numpy())
        f=end.at(j.start[mask],j.lane[mask],steps)!=0
        pool=slot,steps,j.weight[slot].astype(float),f
        ref=z['reference']['slot'].numpy(),z['reference']['values'].numpy()
        # The final row retains h itself. A per-group mass ratio would lose within-bin changes.
        v=np.vstack((pack(self.g,self.u,pool,ref,self.n),pack(self.zero,self.ones,pool,ref,1)))
        if r['rank']==0:
            assert self.last is None
            self.last=r['index'],v
        else:
            assert r['rank']==1 and self.last[0]==r['index']
            self.by_block.append(v+self.last[1])
            self.last=None

    def finish(self,rows):
        assert self.last is None
        a=np.stack(self.by_block)
        assert a.shape==(len(rows),self.n+1,len(NAMES))
        observed=np.asarray([r['pool'] for r in rows])
        energy=np.asarray([r['counts'] for r in rows])
        target=np.column_stack([observed[:,:,0:2].sum(1),observed[:,1:,3].sum(1),
                                energy[:,:,[0,11,12]].sum(1),observed[:,1:,0].sum(1),
                                observed[:,1:,2].sum(1)])
        np.testing.assert_allclose(a[:,-1,:],target,rtol=1.e-10,atol=1.e-7)
        np.testing.assert_allclose(a[:,:-1,[0,3,7]].sum(1),target[:,[0,3,7]],rtol=1.e-10)
        if self.info['actual']==self.info['base']:
            np.testing.assert_allclose(a[:,:-1,:].sum(1),target,rtol=1.e-10,atol=1.e-7)
        return dict(**self.info,values=a.tolist())

"""Read-only accounting: assign each row to the first terminal in its own 32-step block."""
import numpy as np
import torch
from energy_feature import Power

KINDS=('success','failure','open')
FIELDS=('rows','stops','mass_stop','adv2','weighted_adv2','power')


class Observe(Power):
    def __init__(self,actor):
        super().__init__(actor)
        self.values=[]

    @torch.no_grad()
    def row_square(self,dy,ds,dnorm):
        x=super().row_square(dy,ds,dnorm)
        self.values.append(x)
        return x

    def read(self,alg,draw,pool,common):
        self.values=[]
        return super().read(alg,draw,pool,common)

    @torch.no_grad()
    def account(self,st,draw,energy):
        assert len(self.values)==st.step==draw.cursor==32
        x=torch.stack(self.values)
        self.values=[]
        torch.testing.assert_close(x.sum(0).cpu(),energy,rtol=1.e-9,atol=1.e-9)
        raw=[st.dones.squeeze(-1),draw.failed,draw.tasks,draw.weights,st.advantages.squeeze(-1),x]
        return tally(*(v.detach().cpu().numpy() for v in raw))


def labels(stops,failed):
    """0 and 1 require a visible terminal by the end of the clip. 2 is censored."""
    assert stops.shape==failed.shape and not np.any(failed&~stops)
    x=np.full(stops.shape,2,dtype=np.int8)
    for j in range(len(stops)-1,-1,-1):
        if j+1<len(stops):
            x[j]=x[j+1]
        x[j,stops[j]]=failed[j,stops[j]]
    return x


def tally(done,failed,task,weight,adv,power):
    assert done.shape==failed.shape==task.shape==weight.shape==adv.shape==power.shape
    assert np.isin(done,[0,1]).all() and np.isin(failed,[0,1]).all()
    assert task.dtype.kind in 'iu' and task.min()>=0 and task.max()<5
    stop=done.astype(bool)
    y=labels(stop,failed.astype(bool))
    w=weight.astype(float)
    a2=adv.astype(float)**2
    scaled=(w/w.mean()).astype(np.float32).astype(float)
    parts=[np.ones_like(w),stop,w*stop,a2,scaled**2*a2,power]
    key=(5*y+task).ravel().astype(int)
    sums=[np.bincount(key,weights=v.ravel(),minlength=15) for v in parts]
    x=np.stack(sums,1).reshape(3,5,len(parts))
    assert (x>=0).all() and np.isfinite(x).all()
    assert x[1,:,1].sum()==failed.sum() and not x[2,:,1:3].any()
    assert x[:,:,0].sum()==done.size and x[:,:,1].sum()==done.sum()
    np.testing.assert_allclose(x[:,:,-1].sum(),power.sum(),rtol=1e-9)
    return x.tolist()


def inspect(entry,n=4096):
    x=np.asarray(entry['account'])
    assert x.shape==(3,5,len(FIELDS)) and np.isfinite(x).all() and x.min()>=0
    assert (x[:,:,0]>=x[:,:,1]).all() and np.all(x[:,:,:2]==x[:,:,:2].round())
    assert x[:,:,0].sum()==32*n and x[1,:,1].sum()==entry['failure']
    assert not x[2,:,1:3].any() and x[1,:,2].sum()<=entry['failure']*2.8
    np.testing.assert_allclose(x[:,:,-1].sum(),entry['row_square'],rtol=1.e-8)


def report(x):
    x=np.asarray(x)
    assert x.shape==(3,3,5,len(FIELDS)) and (x>=0).all() and np.isfinite(x).all()
    z=x.sum((1,2))
    assert np.all(z[:,0]==z[0,0]) and np.all(x[:,1,:,1].sum(1)==x[0,1,:,1].sum())
    assert (z[:,4]>0).all() and (z[:,5]>0).all()
    a=z[:,4]
    b=z[:,5]/a
    one=(a[2]-a[0])*(b[2]+b[0])*.5
    two=(b[2]-b[0])*(a[2]+a[0])*.5
    within=(x[2,:,:,-1]-x[0,:,:,-1]).sum(1)
    np.testing.assert_allclose([one+two,within.sum()],z[2,5]-z[0,5],rtol=1.e-8,atol=1.e-8)
    return dict(kinds=list(KINDS),fields=list(FIELDS),counts=x.tolist(),totals=z.tolist(),
                portion=(within/z[0,5]).tolist(),weighted=one/z[0,5],rest=two/z[0,5])

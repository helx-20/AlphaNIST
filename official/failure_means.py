"""Separate class contributions to the single-path energy and cross-batch mean."""
import numpy as np

FIELDS=('n','steps','w','wt','w2','raw','adam','wraw','wadam','w2raw','w2adam','centered','scaled')
CLASSES=('success','safety','timeout')


def energy(code,steps,w,norm,base,vec):
    n=len(w)
    assert norm.shape==base.shape==(n,2) and vec.ndim==2 and len(vec)==3
    assert norm.dtype==vec.dtype==base.dtype==np.float64
    assert np.isfinite(vec).all() and (norm>=0).all()
    assert (w>0).all() and code.shape==steps.shape==w.shape==(n,)
    assert (steps>=1).all() and (steps<=350).all() and np.isin(code,(0,1,2)).all()
    w=w.astype(np.float64)
    single=np.column_stack((np.ones(n),steps,w,w*steps,w*w,norm,w[:,None]*norm,
                            w[:,None]**2*norm,base))
    assert single.shape==(n,len(FIELDS)) and np.isfinite(single).all()
    tab=np.stack([single[code==j].sum(0) for j in range(3)])
    # Cauchy: for each label, squared norm of sum(w*g) <= count * sum(w^2*||g||^2).
    bound=tab[:,0]*tab[:,9]
    assert (np.einsum('ij,ij->i',vec,vec)<=bound*(1.+1.e-10)+1.e-12).all()
    assert (vec[tab[:,0]==0]==0).all()
    return tab


def uniform(code,slot,step,w,q):
    """Estimate unsplit uniform-slot costs, preserving the original five-task target."""
    assert code.shape==slot.shape==step.shape==w.shape and np.isin(code,(0,1,2)).all()
    assert (slot>=0).all() and (slot<len(q)).all()
    u=1./(len(q)*q[slot].astype(np.float64))
    assert np.isfinite(u).all() and (u>0).all() and (u<=2.+1.e-8).all()
    fail=code!=0
    s=w.astype(np.float64)
    assert (s>0).all() and np.isfinite(s).all()
    return np.array([u@step,u.sum(),u[fail].sum(),(s[fail]**2/u[fail]).sum()])


class Cross:
    """Use pairs of distinct double-card batches. Include batches with no failures."""
    def __init__(self,scale,a,b):
        assert scale.shape==a.shape==b.shape and scale.ndim==1
        assert (scale>0).all() and all(np.isfinite(x).all() and x.dtype==np.float64 for x in (scale,a,b))
        self.scale,self.a,self.b=scale,a,b
        self.total=np.zeros((3,len(scale)))
        self.wt=np.zeros(3)
        self.n=self.sq=self.blocks=0
        self.diag=np.zeros((2,2,3,3))

    def grams(self,z,t):
        x=z-t[:,None]*self.a
        y=z-t[:,None]*self.b
        out=[]
        for d in (1.,self.scale):
            v=z*d
            w=(x*d)@(y*d).T
            out.append([v@v.T,.5*(w+w.T)])
        return np.asarray(out)

    def add(self,z,tab):
        assert z.shape==self.total.shape and tab.shape==(3,len(FIELDS))
        m=tab[:,0].sum()
        assert m>=0 and float(m).is_integer()
        self.n+=int(m)
        self.sq+=int(m)**2
        self.blocks+=1
        self.total+=z
        self.wt+=tab[:,3]
        self.diag+=self.grams(z,tab[:,3])

    def finish(self):
        div=self.n**2-self.sq
        assert self.blocks>=2 and div>0
        all_grams=self.grams(self.total,self.wt)
        cross=(all_grams-self.diag)/div
        assert np.isfinite(cross).all()
        np.testing.assert_allclose(cross,cross.swapaxes(-1,-2),atol=1.e-10,rtol=1.e-11)
        return dict(order=['raw','adam'],variants=['original','per_step_centered'],
                    blocks=self.blocks,denominator=div,roots=self.n,weighted_steps=self.wt.tolist(),
                    full=all_grams.tolist(),diagonal=self.diag.tolist(),mean=cross.tolist())

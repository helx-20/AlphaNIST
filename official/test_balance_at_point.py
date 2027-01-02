"""Independent envelope and segment split checks, including zero entropy derivatives."""
import numpy as np
from balance_at_point import minimax,parts


def check():
    rng=np.random.default_rng(88144)
    for mask in range(256):
        h=rng.uniform(.01,1.,8)*((mask>>np.arange(8))&1)
        p=rng.normal(size=8)
        b,r=minimax(p,h)
        # Independent search on a closed interval that contains the minimizer.
        lo,hi=0.,1.+(np.abs(p[h>0]/h[h>0])).max(initial=0.)
        f=lambda x: np.abs(p-x*h).max()
        for _ in range(155):
            x,y=(2*lo+hi)/3,(lo+2*hi)/3
            if f(x)>f(y):lo=x
            else:hi=y
        np.testing.assert_allclose([f(b),r],f((lo+hi)/2),atol=1.e-11,rtol=1.e-10)
    for p,h,g in [([.1,.2],[1,2],(.1,0)),([-.5,.1],[2,1],(0,.5)),
                  ([.4,.2],[0,1],(0,.4)),([0,0],[1,0],(0,0)),
                  ([1,4],[1,1],(2.5,1.5))]:
        np.testing.assert_allclose(minimax(p,h),g,atol=1.e-15)
    b=.0024
    p=rng.normal(size=(5,200,20,8))
    h=rng.uniform(.2,1.,p.shape)
    raw={'policy':p,'entropy':h,'assigned':p-b*h}
    rows=[]
    for i in range(5):
        rows.append(dict(positions=4000,first={k:x[i,:,0].mean(0) for k,x in raw.items()},
                         all={k:x[i].mean((0,1)) for k,x in raw.items()}))
    ans=parts(rows,b)
    for k,x in raw.items():
        np.testing.assert_allclose(ans[k][2],x[:,:,1:].mean((0,1,2)),atol=1.e-13)
    print('SCALAR_BETA_OK 256+5 20000')


if __name__=='__main__':check()

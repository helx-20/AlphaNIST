"""Tiny explicit slot sums include repeated births, zero hits, boundary bins and negative estimates."""
import numpy as np
from scipy.sparse import csr_matrix
from slot_cross import assess,weights,means,residual,pair


def run():
    q=np.array([.15,.15,.18,.17,.21,.14])
    p=np.array([1./12]*3+[.25]*3)
    idx=np.arange(6)//3
    blocks=np.arange(12)%6
    a=np.array([0,0,1,3,3,4,4,4,0,1,0,1])
    b=np.array([3,1,0,1,1,5,1,4,5,3,0,4])
    t=np.arange(1.,13.)
    v=np.column_stack((t**2,(t+3)**1.5))
    z=[dict(block=blocks,slot=s,steps=t,values=y) for s,y in [(a,v),(b,v[::-1])]]
    c=means(z[0],q,p)
    x=[residual(u,q,p,c) for u in z]
    np.testing.assert_allclose(x[0].mean(0),0.,atol=1.e-11)
    w=weights(np.random.default_rng(3),6,100)
    np.testing.assert_allclose(w.reshape(100,3,2).sum(2),2.)
    out=assess(z,q,p,idx,c,100,9,6)
    for j,col in enumerate(('raw','adam')):
        h=out[col]
        rx,ry=[np.bincount(s['slot'],weights=y[:,j],minlength=6)/12. for s,y in zip(z,x,strict=True)]
        v0=[]
        for k in range(2):
            m=idx==k
            val=(rx[m]*ry[m]/p[m]).sum()-rx[m].sum()*ry[m].sum()/p[m].sum()
            np.testing.assert_allclose(val,h['bins'][k]['point'],atol=1.e-12)
            v0.append(val)
        assert h['bins'][0]['missed']==1 and h['bins'][0]['both']==2
        assert h['bins'][0]['floor'] and not h['bins'][1]['floor']
        np.testing.assert_allclose([h['all']['point'],h['free']['point']],[sum(v0),v0[1]],atol=1.e-12)
    u=csr_matrix(np.eye(2))
    m,_,_=pair(u[:,[0,1]],u[:,[1,0]],np.ones(2))
    assert m[0,0]<0
    # A signed estimate need not be positive when the two panels disagree.
    x=csr_matrix([[1.,0.]])
    y=csr_matrix([[0.,1.]])
    np.testing.assert_array_equal(pair(x,y,np.array([.5,.5]))[0],[[-1.]])
    print('slot cross terms, missing observations, signed and binding-bin checks passed')


if __name__=='__main__':
    run()

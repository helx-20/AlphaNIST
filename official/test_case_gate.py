"""Complete enumeration of paired acceptance results, independent of any real bank."""
from itertools import product
import numpy as np
from case_gate_rows import codebook
from case_gate_code import flags


def test():
    z=np.array(list(product((0,1),repeat=10)),bool)
    n=len(z)
    slot=np.tile(np.arange(n),2)
    bad=np.vstack((z[:,:3],z[:,3:6]))
    meas=dict(ok=~bad,slot=slot,gap=np.where(bad[:,:2],[-.51,-2.02],[-.5,-2.]))
    depth=np.zeros((n,2,2))
    depth[:,0,0]=np.where(z[:,6],.50001,.5)
    depth[:,1,0]=np.where(z[:,8],.1,0.)
    depth[:,1,1]=np.where(z[:,7],2.0001,2.)
    code,touched,details=codebook(meas,depth,z[:,9])
    gp=flags(code)
    for i,row in enumerate(z.tolist()):
        f=row[:3]
        g=row[3:6]
        any_reject=any(f+g)
        moving=f!=g
        a,b,c,d=row[6:]
        base=(f[0] or g[0])+2*(f[1] or g[1])+4*(f[2] or g[2])+8*moving
        assert code[i]==base+16*a+32*b+64*c+128*d
        assert touched[i] and gp['any'][i]==any_reject and gp['always'][i]==(any_reject and not moving)
        assert gp['same_warn'][i]==(c and d)
        assert gp['warn_pass'][i]==(d and not any_reject)
        assert gp['over_same_pass'][i]==(c and (a or b) and not any_reject)
    assert details['change']==896
    code2,_,_=codebook({k:v[::-1] for k,v in meas.items()},depth,z[:,9])
    np.testing.assert_array_equal(code2,code)
    print('1024 paired acceptance and geometry combinations, reverse order identical')


if __name__=='__main__':
    test()

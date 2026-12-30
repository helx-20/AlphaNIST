"""Direct per-trajectory checks for common-prefix validation and the unresolved class."""
import numpy as np
from tape_check import seq,earliest,gap,bins,omitted_flags,tab,END


def check():
    rng=np.random.default_rng(50148)
    cases=0
    for size in (1,3,120):
        for _ in range(30):
            n=rng.integers(1,376,size=size)
            w=rng.integers(1,n+1,size=size)
            b=np.cumsum(n)-n
            cmd=rng.normal(size=(n.sum(),2))
            direct=np.vstack([cmd[j:j+k] for j,k in zip(b,w)])
            np.testing.assert_array_equal(direct,cmd[seq(b,w)])
            h=rng.random(n.sum())<.02
            mark=np.array([next((i+1 for i,u in enumerate(h[j:j+k]) if u),0) for j,k in zip(b,n)])
            np.testing.assert_array_equal(earliest(h,n),mark)
            rate=np.histogram(mark,bins=[-1,1,2,9,33,376])[0]
            np.testing.assert_array_equal(bins(mark),rate)
            cases+=size
    n=np.array([1,8,30,375,7,15,5],dtype=int)
    y=np.zeros((7,5),bool)
    y[0,[1,3]]=True
    y[1,2]=y[2,3]=y[3,4]=y[4,0]=y[6,1]=True
    a=omitted_flags(y,n,n)
    assert a.tolist()==[1,2,0,4,3,END,1]
    z=n.copy()
    z[5]+=1
    try:
        omitted_flags(y,n,z)
    except AssertionError:
        pass
    else:
        raise AssertionError('premature blank')
    z=dict(y=y,n=n,b=n.cumsum()-n,x=np.zeros((n.sum(),21)),start=np.zeros((7,13)))
    v={k:a.copy() for k,a in z.items()}
    v['x'][0,0]=.0003
    v['x'][8,7]=5.5
    v['x'][6,2]=.0015
    p=gap(z,v)
    assert p['mm'][:2].tolist()==[0,6] and p['position'][:2].tolist()==[1,6]
    assert p['force'][1]==8
    print('PASS',cases,'trajectories, censorship, simultaneous flags, 1/8/32 boundaries')


if __name__=='__main__':
    check()

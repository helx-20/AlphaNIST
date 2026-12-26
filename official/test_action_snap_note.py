"""Recreate the reported errors from pairs. Verify hashes and IDs of the four short pilots."""
from pathlib import Path
import numpy as np
from action_snap import metrics
from action_snap_note import check,constant,scales,error,data


def run():
    root=Path(__file__).resolve().parent
    alpha=scales(root)
    assert 0.32<alpha['B']==alpha['D']<.34 and .25<alpha['C']==alpha['A']<.27
    for i in range(2):
        rng=np.random.default_rng(i+8806)
        x=rng.random(37)
        y=rng.integers(0,2,37).astype(float)
        v=rng.choice([-1,1],size=37)
        z=np.full(37,9)
        rv=metrics(x*v,y*v,z)
        w,h=constant(rv)
        ref=np.mean((y-y.mean())**2)*1000
        raw=np.mean((x-y)**2)*1000
        np.testing.assert_allclose([w,h],[ref,ref-raw])
        for k in (0.,1.,*alpha.values()):
            np.testing.assert_allclose(error(rv,k),np.mean((k*x-y)**2)*1000)
        ri=metrics(x*v,y,z)
        full=np.array([metrics(y*v,y*v,z),rv,rv,ri])
        a=np.tile(full,(2,39,1,1))
        check(a)
        for j in range(11):
            b=a.copy()
            b[-1,1,2,j]=-10 if j!=7 else -1
            try:
                check(b)
                raise RuntimeError(j)
            except AssertionError:
                pass
    pilot=data(root,74,36)
    assert [int(a[:,0].sum()) for a in pilot.values()]==[320,313,311,295]
    print('signed snapshot errors, four pilots and frozen coefficients OK')


if __name__=='__main__':
    run()

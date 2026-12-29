"""Exercise paired terminal-cause accounting and slot-shared changes without using any training results."""
import contextlib,io
import numpy as np
from force_stats import analyze,order
from force_panel import counts,transfers
from force_note import LINKS,ARMS,AGES,render,shifts


def test():
    rng=np.random.default_rng(105092)
    # The direction of the transfer matters even if every off-diagonal cell is populated.
    for _ in range(200):
        v=rng.integers(0,300,size=(6,6))
        u=shifts(v)
        assert u[6]==u[8]+u[10]-u[7]-u[9]
        assert u[7]==v[1:4,0].sum() and u[9]==v[1:4,4:].sum()
        assert np.array_equal(u[:7],-np.array(shifts(v.T)[:7]))
    p={}
    groups={}
    for a in AGES:
        y={m:rng.choice(6,size=(5,5,4096),p=[.95,.01,.01,.01,.01,.01]) for m in ARMS}
        for m in ARMS:
            groups[m,a]=np.array([0,1,1,1,1,2],np.int8)[y[m]]
        pairs={m+'_to_'+n:transfers(y[m],y[n]) for m,n in LINKS}
        flags={m:{k:[0]*5 for k in ('outside_no_force','abnormal_only','goal_safety','force_outside')} for m in ARMS}
        p[a]={'reasons':{'transfers':pairs,'counts':{m:counts(z) for m,z in y.items()}},'flags':flags}
    groups['start',84]=groups['P',85]
    slots=np.broadcast_to(np.arange(4096)%20,(5,5,4096))
    d=analyze(np.stack([groups[k] for k in order()],-1),slots,100)
    f=io.StringIO()
    with contextlib.redirect_stdout(f):
        render(d,p)
    assert f.getvalue().count('](forcePoint')==8
    print('200 changes, 8 points, 18 contrasts, 2 arms OK')


if __name__=='__main__':
    test()

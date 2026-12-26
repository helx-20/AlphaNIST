"""An omitted checkpoint leaves a gap in the time axis. Verify all pair definitions."""
import numpy as np
from slope_room_stats import AGES,KEYS,slopes,contrasts,FACTORS


def expected(p,omit=None):
    t=np.array(AGES)
    use=np.ones(len(t),bool) if omit is None else t!=omit
    v=[]
    for i in (0,2):
        a,b=p[use,i:i+2].T
        for col in [a,b]+[b-r*a for r in FACTORS]:
            v.append(np.polyfit(t[use],col,1)[0])
    return np.array(v)


def main():
    rng=np.random.default_rng(72)
    a=np.array(AGES)-73
    x=np.column_stack((97.+a/10,97.+a/5,99.+a/30,99.-a/30))
    assert np.allclose(slopes(x),[.1,.2,.1,.095,.075,0.,1/30,-1/30,-2/30,-2.05/30,-2.25/30,-3/30])
    for omit in [None,*AGES]:
        assert np.allclose(slopes(x,omit),slopes(x))
        w=x+rng.normal(size=x.shape)
        assert np.allclose(slopes(w,omit),expected(w,omit))
    y=np.stack([x+rng.normal(size=x.shape) for _ in range(60)])
    s=contrasts(x,y)
    assert list(s['rows'])==list(KEYS) and s['family']==s['defined']==12
    b=np.stack([expected(u) for u in y])
    z=expected(x)
    c=np.quantile((abs(b-z)/b.std(axis=0,ddof=1)).max(axis=1),.95)
    assert abs(c-s['critical'])<1.e-10
    for j,k in enumerate(KEYS):
        r=s['rows'][k]
        assert abs(r['se']-b[:,j].std(ddof=1))<1.e-11
        assert np.allclose(r['joint'],z[j]+np.array([-1,1])*c*r['se'])
        assert len(r['omit'])==8
    z=contrasts(x,np.repeat(x[None],20,axis=0))
    assert z['defined']==0 and z['critical'] is None and all(r['joint'] is None for r in z['rows'].values())
    y[:,:,1]=y[:,:,0]
    assert contrasts(x,y)['defined']==11
    for bad in (np.zeros((7,4)),np.ones((4,8)),np.full((8,4),np.inf)):
        try:slopes(bad)
        except AssertionError:continue
        raise AssertionError('input guard')
    print('slope_room_stats ok')


if __name__=='__main__':
    main()

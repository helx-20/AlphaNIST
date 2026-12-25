"""Compare family indexing to independent scalar products and deliberately break denominators."""
import numpy as np
from cut_stats import DIRECT,SHORT,compare,direct,short,DSEED,SSEED


def example(rng):
    n=rng.integers(450,600,(288,1))
    births=rng.integers(3400,7500,(288,1))
    main=rng.uniform(.7,1.2,(288,3))*[60,800,120]*n
    delta=rng.uniform(.5,1.6,(288,4,3))*[2.,55.,7.]*births[:,:,None]
    return np.column_stack([n,main,births,delta.reshape(288,-1)])


def run():
    rng=np.random.default_rng(8317)
    a,b,c=[example(rng) for _ in range(3)]
    u=rng.uniform(.8,1.3,(288,3))*c[:,1:4]
    e=np.tile(c[:,11:].reshape(288,2,1,3),(1,1,3,1))
    e[:,:,:,0]*=np.sort(rng.uniform(.1,1.,(288,2,3)),axis=2)
    e[:,:,:,1:]*=rng.uniform(-.6,1.,(288,2,3,2))
    v=e.reshape(288,18)
    d,ok=direct(a,b,np.column_stack((c,u)))
    f,ok2=short(a,np.column_stack((c,v)))
    assert ok.all() and ok2.all()
    for i in (0,22,170,287):
        for j in range(2):
            def plain(t):
                return t[1]/t[0]*t[2+j]/t[0]
            def add(t,z):
                return (t[1]/t[0]+z[0]/t[4])*(t[2+j]/t[0]-z[1+j]/t[4])
            def arm(t,k):
                return add(t,t[5+3*k:8+3*k])
            old,ten,own=a[i],b[i],c[i]
            cm=plain(old)
            um=u[i,0]*u[i,1+j]/own[0]**2
            expected={}
            small={}
            for title,other in (('ten',ten),('risk',old)):
                base=plain(own)-plain(other)
                expected[f'vs_{title}_0']=base/cm
                for k,n in enumerate((4,8,16,32)):
                    x=arm(own,k)
                    expected[f'within_{n}']=(x-plain(own))/cm
                    if n<16:
                        continue
                    expected[f'vs_{title}_{n}']=(x-arm(other,k))/cm
                    expected[f'interact_{title}_{n}']=((x-plain(own))-(arm(other,k)-plain(other)))/cm
                    expected[f'uniform_{n}']=x/um-1.
                    for t in range(3):
                        z=add(own,e[i,k-2,t])
                        small[f'{n}_{t+1}_full']=(z-x)/cm
                        small[f'{n}_{t+1}_none']=(z-plain(own))/cm
            assert set(DIRECT)==set(expected) and set(SHORT)==set(small)
            np.testing.assert_allclose(d[i,:,j],[expected[k] for k in DIRECT],atol=1.e-12)
            np.testing.assert_allclose(f[i,:,j],[small[k] for k in SHORT],atol=1.e-12)
    stats=compare(a,b,c,u,v,reps=192)
    for k,n,seed in [('direct',32,DSEED),('short',24,SSEED)]:
        s=stats[k]
        assert s['family']==n and s['seed']==seed and s['valid'] and len(s['rows'])*2==n
        for z in s['rows'].values():
            for t in ('raw','adam'):
                p=z[t]
                np.testing.assert_allclose(p['joint'],p['value']+s['critical']*p['sd']*np.array([-1,1]))
    # Same direct and shortened full path on every draw, so short-minus-full must degenerate.
    entire=np.repeat(c[:,11:].reshape(288,2,1,3),3,axis=2)
    s=compare(a,b,c,u,entire.reshape(288,-1),reps=80)
    assert not s['short']['valid'] and s['short']['reason']=='degenerate'
    a[:,0]=0.
    s=compare(a,b,c,u,v,reps=80)
    assert not s['short']['valid'] and not s['direct']['valid']
    print('Independent scalar checks on both axes, 32 direct and 24 cut intervals and invalid cases passed')


if __name__=='__main__':
    run()

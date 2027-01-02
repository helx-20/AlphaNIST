"""Enumerate archive reuse, compare named counts and bootstrap the same matched slot draws."""
import numpy as np
from fair_panel import GROUPS,CASES,prior,SEED,analyze,name
from fair_scale import stamp as stamp_for_test


def test():
    rng=np.random.default_rng(624)
    assert list(CASES)==[f'fair{a}{p}{u}' for a,u in [('w','113'),('p','113'),('p','120')] for p in 'nhf']
    seen=0
    for k,(g,p) in CASES.items():
        assert name(g,p)==k
        ids=[j for j in range(5) if prior(k,j)]
        assert ids==([2,4] if g=='w113' else [1,3] if p=='n' else [])
        item=stamp_for_test(k)
        assert item['device']==1 and item['factor']==dict(n=1.,h=.5,f=.4)[p]
        assert [s for j,s in enumerate(item['seeds']) if j not in ids]==item['requests']
        seen+=len(ids)
    assert seen==10
    for n in [2,3]:
        slots=np.tile(np.arange(4096)//4,(5,5,1))
        y={k:rng.integers(0,4,slots.shape,dtype=np.int8) for k,(v,p) in CASES.items() if v in GROUPS[:n]}
        z=analyze(y,slots,GROUPS[:n],100)
        assert z['family']==(11 if n==2 else 22)
        assert z['pairs']['w113_p113_h']==('fairwh113','fairph113')
        assert z['pairs']['p113_fh']==('fairpf113','fairph113')
        if n==3:
            assert z['pairs']['p120_p113_n']==('fairpn120','fairpn113')
            assert z['pairs']['w113_p120_f']==('fairwf113','fairpf120')
        rng2=np.random.default_rng(SEED)
        mu={k:np.mean(a==0)*100 for k,a in y.items()}
        sims={k:np.zeros(100) for k in y}
        for i in range(5):
            for j in range(5):
                picks=rng2.integers(0,1024,(100,1024))
                for k,a in y.items():
                    sims[k]+=(a[i,j]==0).reshape(1024,4).sum(1)[picks].mean(1)
        for k,(a,b) in {**z['pairs'],**z['gaps']}.items():
            mu[k]=mu[a]-mu[b]
            sims[k]=sims[a]-sims[b]
            assert abs(mu[k]-z['items'][k]['pp'])<1.e-9
        keys=list(z['items'])
        a=np.array([mu[q] for q in keys])
        b=np.array([sims[q] for q in keys]).T
        se=b.std(0,ddof=1)
        crit=np.quantile(np.abs((b-a)/se).max(1),.95)
        assert abs(crit-z['critical'])<1.e-10
        for i,k in enumerate(keys):
            assert np.max(abs(a[i]+np.array([-1,1])*crit*se[i]-z['items'][k]['joint']))<1.e-10
    print('45 label-bank pairs, 35 new files, 10 reuses, 11 and 22 paired intervals passed')


if __name__=='__main__':test()

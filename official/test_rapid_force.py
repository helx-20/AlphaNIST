from pathlib import Path
import numpy as np
from rapid_replay import args, specs
from rapid_stats import stats, classify, paired, compare, FLAGS, ARMS, DELTA


def reject(f,*a):
    try:
        f(*a)
    except AssertionError:
        return
    raise AssertionError('should fail')


def check():
    assert [specs(k)[0] for k in ARMS]==[0,0,2,2,1]
    assert [specs(k)[2] for k in ARMS]==[.01,.0025,.01,.0025,.00125]
    assert args(Path('case120rapid/pilote1a.pt'))==('pilot','e','1','a')
    reject(args,Path('case120rapid/pilote2a.pt'))
    reject(args,Path('case120rapid/formalz1a.pt'))
    reject(args,Path('case120gap/formalb1a.pt'))
    x=np.full((4,32),50.)
    x[1,-1]=51.
    x[2,0:2]=51.
    x[3,-2:]=51.
    u=classify(x)
    assert u.tolist()==[[False,False,False],[True,True,False],[False,True,True],[True,True,True]]
    reject(classify,x[:,:31])
    reject(classify,-x)
    x[0,0]=np.nan
    reject(classify,x)
    rng=np.random.default_rng(712)
    group=np.repeat(np.arange(5),18)
    units=group*100+np.tile([0,0,1,2,3,4,4,5,5,6,6,6,7,7,7,7,8,9],5)
    data={k+r:classify(rng.exponential(16.,size=(len(group),32))) for k in ARMS for r in '12'}
    d=stats(data,units,group,count=300)
    assert d['units']==50 and d['n']==90 and len(d['intervals'])==15
    assert d==stats(data,units,group,count=300)
    for label,co in DELTA.items():
        for j,flag in enumerate(FLAGS):
            total=np.zeros(len(group))
            for k,v in co.items():
                for r in '12':
                    total+=.5*v*data[k+r][:,j]
            y=d['intervals'][label+'_'+flag]
            assert y['diff']==total.sum()
            var=0.
            for h in range(5):
                mean=total[group==h].mean()
                for s in np.unique(units[group==h]):
                    var+=sum(total[units==s]-mean)**2
            np.testing.assert_allclose(y['se']**2,var,atol=1.e-9)
    bad=units.copy()
    bad[0]=bad[-1]
    reject(stats,data,bad,group,100)
    equal=stats(dict.fromkeys(data,data['a1']),units,group,count=200)
    assert equal['critical']==0. and equal['variable']==0
    assert all(t['diff']==0 and t['interval'] is None for t in equal['intervals'].values())
    print('three force indicators, fixed counts, clock arms, all 15 clustered errors and negative cases passed')


if __name__=='__main__':
    check()

"""Cohort edges, slot reuse, fan limits and quarter-weight descendants."""
import numpy as np

from refresh_forks import capacities,summary,N,TICKS,profile
from test_seed_selection import reject


def record(root,slot,unsafe,w):
    return [root,root,slot,unsafe,w,w,1]


if __name__=='__main__':
    a=24*N
    b=a+(TICKS+1)*N
    # Two separate first splits in the same slot and tick plus one in the other rank.
    fork=np.array([[24,5,0,2,12,8],[24,5,0,2,6,16],[24,5,0,4,12,8],[24,8197,1,2,12,8]])
    f=np.array([record(a,5,1,.5),record(a,5,1,.25),record(a+1,5,0,.25),
                record(b,8197,1,.5)],dtype=float)
    other=np.array([record(a+2,8,1,4/3),record(a+3,9,0,1)])
    assert capacities(fork,f)==1
    q=summary(fork,f,other)
    assert q['children']==9 and q['selected']==3 and q['copies']==6
    assert q['safety']['starts']==2 and q['safety']['additional_paths']==1
    assert q['safety']['mass']==1.25 and q['safety']['outside_mass']==4/3
    assert q['safety']['hit_rate']==2/3 and q['safety']['share_of_failed_starts']==2/3
    assert q['safety']['share_of_mass']==1.25/(1.25+4/3)
    bad=f.copy()
    bad[-1,1]=a
    reject(lambda:capacities(fork,bad))
    bad=f.copy()
    bad[1,4]=.5
    reject(lambda:capacities(fork,bad))
    bad=f.copy()
    bad[2,2]=6
    reject(lambda:capacities(fork,bad))
    reject(lambda:capacities(fork[1:],f))
    # Last start with 350 ticks of observation is included. The next one is excluded.
    splits=np.array([[tick,k,k,2,12,8] for tick in (15,16,17) for k in range(5)])
    rows=np.array([record(tick*N+k,k,1,.5) for tick in (15,16,17) for k in range(5)])
    born=rows[:,1].astype(int)//N
    covered=(rows,rows[:,2].astype(int),born+10,born)
    r=profile(splits,covered,16,366)
    assert r['first_born']==r['last_born']==16
    assert r['total']['selected']==5 and r['total']['safety']['paths']==5
    assert r['total']['timeout']['share_of_mass'] is None
    print('REFRESH_FORKS_OK')

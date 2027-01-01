"""Second moments of the original four-card near-uniform layout. Integers/rationals only."""
from fractions import Fraction as Q
from collections import Counter
from pathlib import Path
import json
N=131072
R=20
CYCLE=tuple((2*(j//4))%5+10*(j%2)+5*((j%4)//2) for j in range(R))
assert sorted(CYCLE)==list(range(R))
PROFILE={f'first{n}':tuple(Q(int(t<n),n) for t in range(R)) for n in (1,4,10,20)}
PROFILE['adam']=tuple(Q(1,10)*Q(9,10)**(19-t) for t in range(R))


def groups(n):
    assert n>=8 and n%8==0
    # Stable sort of exchangeable counts, then concatenate 2 or 3 tickets per row.
    for c,start in ((2,0),(3,n)):
        full,rem=divmod(n//2,R)
        for r in range(R):
            copies=full+int(r<rem)
            if copies:
                yield c,(start+c*r)%R,copies


def moment(n,h,cycle=CYCLE):
    assert len(h)==R and sorted(cycle)==list(range(R))
    assert sum(z for _,_,z in groups(n))==n
    mean=sum(h)
    u=[]
    for shift in range(R):
        ticket=[Q(0)]*R
        for k,col in enumerate(cycle):
            ticket[(col+shift)%R]=h[k]
        freq=Counter()
        for c,start,copies in groups(n):
            w=Q(R,c)*sum(ticket[(start+i)%R] for i in range(c))
            freq[w]+=copies
        assert sum(freq.values())==n
        q=sum(w*m for w,m in freq.items())/n
        a=sum((w-q)**2*m for w,m in freq.items())/n
        u.append((q,a))
    assert sum(q for q,_ in u)/R==mean
    A=sum(a for _,a in u)/R
    B=sum((q-mean)**2 for q,_ in u)/R
    # Relative to one same-pool uniform draw of n/8 rows without replacement.
    return A,B,A/7,(n-1)*B/7


def exact(n=N):
    return {k:[str(x) for x in moment(n,h)] for k,h in PROFILE.items()}


if __name__=='__main__':
    d=exact()
    assert Q(d['first1'][1])==Q(8,3*N*N)
    assert Q(d['first1'][0])+Q(d['first1'][1])==Q(22,3)
    assert set(d['first20'])=={'0'}
    print(json.dumps(dict(n=N,cycle=CYCLE,table=d),indent=2))

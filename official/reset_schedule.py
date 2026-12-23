"""Interpolate the risk component between refreshes 1 and 19, inclusive."""

SCHEDULE={'bandfront':(.5,0.),'bandback':(0.,.5),
          'bandlight':(.25,.25),'bandheavy':(.75,.75)}
REFRESHES=19


def fraction(method,j):
    assert type(j) is int and 0<=j<=REFRESHES and method in SCHEDULE
    if j==0:
        return 0.
    a,b=SCHEDULE[method]
    return (a*(REFRESHES-j)+b*(j-1))/(REFRESHES-1)


def check_fraction(method,j):
    assert type(j) is int and 0<=j<=19 and method in SCHEDULE
    if j==0:
        return 0.
    if method=='bandfront':
        return (19-j)/36.
    if method=='bandback':
        return (j-1)/36.
    if method=='bandlight':
        return .25
    if method=='bandheavy':
        return .75
    raise ValueError(method)


def record(method,history):
    assert method in SCHEDULE
    rows=[q for worker in history for q in worker['history']]
    assert len(history)==2 and all(len(worker['history']) in (3,20) for worker in history)
    def average(chosen):
        n=sum(v['starts'] for v in chosen)
        assert n>0
        return dict(starts=int(n),**{k:float(sum(q[k]*q['starts'] for q in chosen)/n)
                                    for k in ('mix','tv')})
    for worker in history:
        for j,v in enumerate(worker['history']):
            assert v['mix']==fraction(method,j)==check_fraction(method,j)
            assert 0.<=v['tv']<=v['mix']+1.e-12
    return dict(endpoints=list(SCHEDULE[method]),refreshes=REFRESHES,
                full=average(rows),after_first=average([q for q in rows if q['first']>0]))

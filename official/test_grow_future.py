"""Check shared random-number cutoffs, lag, ties, and failure counts per simulation step."""
import numpy as np

from grow_future import windows,tally,metrics,METHODS
from grow_future_note import render
from contextlib import redirect_stdout
from io import StringIO


def fixture():
    # The first birth on the update tick is still on the previous law. The second
    # also has to be dropped because another training arm used its random number.
    row=dict(when=np.array([64000,64001,64001,64002,95650,95651]),
             slots=np.array([0,1,2,2,3,4]),duration=np.array([8,8,10,350,350,13]),
             where=np.array([0,1,2,3,4,5]),birth=np.array([64000,64001,64001,64002,95650,95651]),
             terminal=np.array([64007,64008,64010,64351,95999,95663]),
             safety=np.array([1,1,1,0,0,1]),slot=np.array([0,1,2,2,3,4]))
    return tally(row,64001,95650,2,5)


def test():
    w=list(windows(7000))
    assert len(w)==7 and w[2]==(1,64001,95650) and w[3]==(1,64001,127650)
    assert w[-1]==(3,192001,223650)
    assert list(windows(60))[-1]==(3,1537,1570)
    h,cost,c=fixture()
    assert c==dict(begin=2,end=5,floor=2,dropped=1)
    assert h.sum(1).tolist()==[3,1,2] and cost.tolist()==[0,0,360,350,0]
    q=np.full(5,.2)
    t=np.arange(5)
    tables={m:np.array([q,[.1,.1,.5,.2,.1],[.2,.1,.4,.2,.1],[.1,.1,.1,.6,.1]]) for m in METHODS}
    for j in range(4):
        d=metrics(t,q,h,cost,tables,j,{})
        assert len(d)==1+2*min(3,1+j)
        assert abs(d['uniform']['per_10k'][0]-30000/710)<1.e-10
        if j>=1:
            z=d['growplain'+str(j)]
            if j<3:
                assert abs(z['top10'][0]-1/3)<1.e-12
                assert abs(z['top10'][1]-.5)<1.e-12
            else:
                assert abs(z['top10'][0]-1/6)<1.e-12
                assert z['top10'][1]==0.
    z=dict(windows=[])
    for j,first,last in windows(7000):
        z['windows'].append(dict(index=j,through=last+350,counts=[3,1,2],steps=710,ranks=[c],
                                 methods=metrics(t,q,h,cost,tables,j,{})))
    out=StringIO()
    with redirect_stdout(out):
        render(z)
    doc=out.getvalue()
    assert '64–65' in doc and '62–64' in doc and '60–61' in doc and '终点' not in doc
    assert 'nan' not in doc and '\\frac' in doc
    h[2]=0
    d=metrics(t,q,h,cost,tables,3,{})
    assert d['uniform']['top1'][2] is None
    assert d['growtree3']['top10'][2] is None


if __name__=='__main__':
    test()
    print('future-window risk checks passed')

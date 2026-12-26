"""All plotted values have independent arithmetic checks and come from matched parents."""
from tempfile import TemporaryDirectory
from failure_chart import *
from test_failure_joint import inputs
from failure_joint import table
from failure_stats import data, inference
from test_failure_design import toy,write
from failure_design import RAW,VAL,FIT,freeze,review


def fixture():
    laws={}
    arrays=[]
    for j,k in enumerate(('ten','slot')):
        m,f=inputs(j,'formal')
        x=data(f,m)
        arrays.append(x)
        laws[k]=table(x,f)
    d=dict(tables=laws,estimates=inference(*arrays,reps=300))
    with TemporaryDirectory() as temp:
        root=Path(temp)
        ten=write(root/RAW,toy(1)[0])
        fit=write(root/FIT,freeze(root,ten))
        slot=write(root/VAL,toy(2)[0])
        r=review(root,ten,fit,slot)
    return d,r


def test():
    d,v=fixture()
    fig=make(d,v)
    assert len(fig.axes)==4
    assert len(fig.axes[0].lines)==8
    assert all(len(a.lines)==7 for a in fig.axes[1:])
    assert len(top_data(d))==4 and len(design_data(v))==9
    cases=[(d['tables']['slot']['moments']['classes']['success']['energy'],0),
           (d['estimates']['success']['rows']['ten:scaled'],'value'),
           (v['arms']['joint']['objectives'],1),(v['arms']['slot'],'ess_per_10k')]
    for a,k in cases:
        z=a[k]
        a[k]=1.+100.*abs(z)
        try:
            top_data(d)
            design_data(v)
        except AssertionError:pass
        else:raise AssertionError(k)
        a[k]=z
    print('Per-episode ratios, centered shares, three proposals and four deliberate mismatches checked')


if __name__=='__main__':
    test()

"""Verify each seeded family on synthetic data, including paired changes and identical outcomes."""
import numpy as np
import midway_stats as w


def check(extra):
    labels=w.order(extra)
    rng=np.random.default_rng(7181)
    m=16 if extra else 12
    slots=rng.integers(0,18,(5,5,50))
    y=rng.integers(0,3,(*slots.shape,m))
    v=w.analyze(y,slots,extra,200)
    truth=(y==0).mean((0,1,2))*100
    assert v['seed']==(970224 if extra else 970208)
    assert v['family']==(15 if extra else 10) and v['coverage']==.975
    for item,row in v['items'].items():
        left,right,win=item.split('_')
        assert left==('Z' if extra else 'E')
        r=[]
        for a in ([85,86,87,88] if win=='full' else [int(win)]):
            r.append(truth[labels.index((left,a))]-truth[labels.index((right,a))])
        np.testing.assert_allclose(row['pp'],np.mean(r),atol=1.e-10)
    same=w.analyze(np.broadcast_to(y[...,:1],y.shape),slots,extra,200)
    assert not any(same['status'].values()) and same['critical'] is None
    assert all(t['joint'] is None for t in same['items'].values())
    x=np.arange(200.)-100
    q=w.intervals({'a':0.,'b':0.},{'a':x,'b':-x},('a','b'))
    assert q['critical']==np.quantile(np.abs(x)/np.std(x,ddof=1),.975)
    print(v['seed'],v['family'],'ok')


if __name__=='__main__':
    check(False)
    check(True)

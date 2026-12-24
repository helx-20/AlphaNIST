"""Recover the old ratio estimates, control the comparison and its exact overlap."""
import numpy as np
from expand_stats import analyze
from price_pair import infer,reconcile


def tables_test():
    # Build two distinct masks, including negatives and shared rows.
    mk=np.array([[1,1,1],[0,1,1],[0,1,0],[0,0,1],[1,1,0]],bool)
    a=np.array([[i,i+1,(-1)**i*(i+100),2**i,i%3,int(i%3==2),int(i%3>0)] for i in range(5)],float)
    out=reconcile(a,mk)
    assert out['groups']['ratio24']['n']==2
    assert out['overlap']['ratio24']['common']['raw']==100
    assert out['overlap']['ratio48']['common']['n']==2
    assert out['overlap']['ratio48']['price_only']['n']==1
    assert reconcile(a[:0],mk[:0])['groups']['price24']['n']==0
    for orig in [a,a[::-1]]:
        x=orig.copy()
        x[0,4]=1+x[0,4]
        try:
            reconcile(x,mk)
        except AssertionError:
            pass
        else:
            raise AssertionError('bad terminal flags accepted')


def stats_test():
    r=np.random.default_rng(8910)
    a=r.uniform(1.,2.,(2,4,32,12))
    a[...,0]+=80.
    a[...,1:3]+=200.
    a[...,4]+=a[...,3]
    a[...,5]+=a[...,4]
    a[...,6:]-=1.7
    orig=analyze(a)
    z=infer(a)
    assert z['defined'] and z['family']==30 and z['passed']==(z['rows']['all']['raw']['price24_ratio24']['single'][1]<0.)
    for age,data in orig['rows'].items():
        for kind,v in data.items():
            q=z['rows'][age][kind]
            for key,base in [('price24_ratio24','top24'),('price24_ratio48','top48')]:
                np.testing.assert_allclose(q[key]['value'],v['top96']['value']-v[base]['value'])
            np.testing.assert_allclose(q['price24_ratio48']['single'],v['add49_96']['single'])
    tied=a.copy()
    tied[...,[5,8,11]]=tied[...,[3,6,9]]
    z=infer(tied)
    assert z['passed'] is None and z['rows']['all']['raw']['price24_ratio24']['constant']
    a[...,1]=-1.
    assert not infer(a)['defined']


if __name__=='__main__':
    from price_pair import age_rows
    for pilot,seq in [(True,np.arange(8910,8914)),(False,np.arange(8000,8256))]:
        for i,key in enumerate(('32','64','96','128')):
            np.testing.assert_array_equal(age_rows(seq,key,pilot),seq[seq%4==i])
        np.testing.assert_array_equal(age_rows(seq,'all',pilot),seq)
    tables_test()
    stats_test()
    print('All price contrasts, old bootstrap IDs, shared-source cancellation and invalid variance checks passed')

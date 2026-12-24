"""Regression tests for the moving averages and independent branches."""
from copy import deepcopy
from history_window import average,check,extra,file,collect,N
import sys


def must_fail(f,*args):
    try:
        f(*args)
    except (AssertionError,KeyError):
        return
    raise AssertionError('invalid data accepted')


def test():
    d,_=file('trainingHistory72')
    raw={x['age']//1000:x for x in d['official']}
    out,_=extra('long69span62','span62',62,raw[59]['policy'],0)
    assert out['success']==100771
    must_fail(extra,'long69span62','span62',62,raw[60]['policy'],0)
    must_fail(extra,'long69span62','span62',62,raw[59]['policy'],1000)
    for row in d['single']:
        must_fail(check,row)
    z=deepcopy(raw)
    p=average(z)
    for i,x in enumerate(p):
        ages=range(54+max(i-3,0),55+i)
        assert x['included']==[a*1000 for a in ages]
        assert x['start']==min(ages)*1000 and x['n']==len(ages)
        assert x['sum_success']==sum(z[a]['success'] for a in ages)
    bad=deepcopy(z)
    del bad[55]
    must_fail(average,bad)
    bad=deepcopy(z)
    bad[56]['policy']=bad[54]['policy']
    must_fail(average,bad)
    must_fail(average,{53:d['historical53'],**z})
    if len(sys.argv)>1:
        data=collect(*map(int,sys.argv[1:]))
        for key in ('official','risk'):
            for x in data[key]:
                group=[p for p in data[key] if x['age']-4000<p['age']<=x['age']]
                assert len(group)==x['n'] and group[0]['age']==x['start']
                c=sum(sum(r['by_task']) for r in group)
                assert c==x['sum_success'] and x['mean']==c/(N*len(group))
        assert [r['success'] for r in data['cool'][:3]]==[101579,101604,101711]
        if int(sys.argv[3])==85:
            assert [r['age'] for r in data['cool']]==[59000,65000,69000,85000]
            assert data['cool'][-1]['success']==101717
            assert not any(x['policy']==data['cool'][-1]['policy'] for x in data['risk'])
            assert collect(int(sys.argv[1]),int(sys.argv[2]),69)['risk']==data['risk']
            must_fail(collect,int(sys.argv[1]),83,85)
        assert data['first_age']==54000
        for arm,expect in [('official','98.335%'),('risk','98.402%')]:
            rows=data[arm]
            assert rows[0]['age']==54000 and rows[0]['success']==100823
            assert all(min(r['included'])>=54000 for r in rows)
            assert [r['n'] for r in rows[:5]]==[1,2,3,4,4]
            assert rows[2]['included']==[54000,55000,56000]
            assert format(rows[2]['mean'],'.3%')==expect
            assert rows[3]['included']==[54000,55000,56000,57000]
        assert data['official'][1]['success']==100580
        assert data['risk'][1]['success']==100786


if __name__=='__main__':
    test()
    print('history window checks passed')

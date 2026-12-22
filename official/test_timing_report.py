import numpy as np

from timing_report import allocate,link,coverage
from timing_diagnostic import curve,calibration


def rejects(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('invalid record')


def test_curve():
    y = np.array([False,True,False,True])
    p = np.array([0.,.001,.25,1.])
    v = curve(y,p)
    assert v['frames']==4 and v['positive']==2
    assert v['bins'][0]['n']==1 and v['bins'][1]['n']==1 and v['bins'][-1]['n']==1
    out = calibration(y,np.array([12,9,7,1]),np.stack([p,p],1))
    assert out['given_safety']['frames']==2 and out['given_safety']['positive']==1
    assert out['product']['frames']==4 and out['product']['positive']==1
    rejects(lambda:curve(y,p*1.1))


def test_room():
    task = np.array([[0]*6+[1]*4,[0]*10])
    age = np.array([[0,0,0,0,1,2,0,0,1,2],[0]*10])
    scores = np.ones((2,10,2))*.5
    scores[0,[4,8]] = [.65,.02]
    r,b = allocate(task,age,scores,[.1,.1],0,2)
    assert b.tolist()==[[2,1],[0,0]]
    assert r['safety'][0].tolist()==[0,0,0,0,1,1,0,0,1,0]
    assert r['mixture'][0].tolist()==[0,0,0,0,0,2,0,0,0,1]
    scores[:,:,1] = 0
    r,b = allocate(task,age,scores,[.1,.1],0,4)
    assert b.tolist()==[[1,0],[0,0]]
    assert r['product'][0,4]==1


def test_start():
    # A first-action failure, then two complete launches and an incomplete one.
    a = np.array([[0,0,0,1,1,1],[1,1,0,0,0,0],[1,1,1,0,0,0],
                  [1,1,2,1,1,1],[2,1,0,0,0,0],[2,1,1,1,0,0],[3,2,0,0,0,0]])[:,None,:]
    d = link(a,np.arange(3),4,0,3)
    empty = np.zeros((7,1),int)
    one = empty.copy()
    one[2:4]=1
    q = coverage(d,dict(safety=empty,mixture=one,product=one))
    assert q['starts']['total']==3 and q['safety']['total']==2 and q['first_action']['total']==1
    for key in ('ever','within_eight','terminal','two_to_eight'):
        assert q['paired']['mixture'][key]['gained']['total']==1
    assert q['rules']['mixture']['frames']==2 and q['rules']['mixture']['starts']['total']==1
    a[3,0,1]=2
    rejects(lambda:link(a,np.arange(3),4,0,3))


if __name__=='__main__':
    test_curve()
    test_room()
    test_start()
    print('TIMING_REPORT_OK')

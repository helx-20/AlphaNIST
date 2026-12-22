import numpy as np

from timing_calibration import fit, inverse, logit, transform, calibrated, fixed_input
from pathlib import Path
from tempfile import TemporaryDirectory
from timing_report import allocate


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('invalid sample was accepted')


def check_fit():
    y = np.zeros((3,100),bool)
    for row,count in zip(y,(10,50,90),strict=True):
        row[:count]=True
    y = y.ravel()
    target = np.repeat([.1,.5,.9],100)
    initial = inverse((logit(target)+1.3)/.72)
    r = fit(initial,y)
    assert r['after']<r['before'] and r['positive']==150
    np.testing.assert_allclose([r['offset'],r['slope']],[-1.3,.72],atol=1.e-8)
    np.testing.assert_allclose(transform(initial,r),target,atol=1.e-9)
    q = fit(1-initial,y)
    assert q['slope']==0 and q['offset']==0
    assert fit(np.ones(len(y)),y)['slope']==0
    assert np.all(np.diff(transform(np.linspace(0,1,101),r))>0)
    a = calibrated(np.stack([initial,initial],1),dict(safety=r,timing=q))
    np.testing.assert_allclose(a[:,0],target)
    np.testing.assert_allclose(a[:,1],.5)
    reject(lambda:fit(initial,y.astype(float)))
    reject(lambda:fit(initial,np.ones_like(y)))
    reject(lambda:fit(np.full(len(y),np.nan),y))
    reject(lambda:transform(np.array([-1.]),r))


def check_capacity():
    task = np.zeros((1,6),dtype=np.int32)
    age = np.array([[0,0,0,0,1,3]])
    raw = np.array([[[.1,.1]]*4+[[.8,.5],[.4,.5]]])
    transformed = raw[:,:,0]**.5
    z,n = allocate(task,age,raw,[.05],0,2,dict(monotone=transformed))
    assert n.tolist()==[[2]]
    assert z['safety'][0,-2:].tolist()==[2,0]
    assert z['monotone'][0,-2:].tolist()==[1,1]
    assert np.all(z['safety']==z['mixture'])
    reject(lambda:allocate(task,age,raw,[.05],0,2,dict(safety=transformed)))
    reject(lambda:allocate(task,age,raw,[.05],0,2,dict(other=transformed[:,:2])))


def check_lock():
    file = Path(__file__).with_name('timingCalibration53.json')
    assert fixed_input(file)['curves']['safety']['fitted_frames']==1259905
    with TemporaryDirectory() as folder:
        dest = Path(folder)/file.name
        dest.write_bytes(file.read_bytes()+b' ')
        try:
            fixed_input(dest)
        except ValueError:
            return
        raise AssertionError('accepted a changed calibration table')


if __name__=='__main__':
    check_lock()
    check_fit()
    check_capacity()
    print('TIME_CALIBRATION_OK')

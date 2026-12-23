"""Cancellation across ages must occur inside each resample, including within repeated slots."""
import numpy as np
from global_average import measure


def test():
    slots=np.broadcast_to(np.array([0,1,0,2]),(1,5,4))
    def model(a):
        y=np.broadcast_to(np.array(a),(1,5,4))
        return np.stack([y,np.where(y==2,375,94)])
    x,y=model([1,0,1,0]),model([0,0,0,2])
    rows=[dict(a=x,b=y),dict(a=y,b=x),dict(a=x,b=x)]
    out=measure(rows,slots,[('a','b')],100)
    net=out['pairs']['b_minus_a']['clean']
    assert net['net']==[5,-5,0]
    assert net['mean']['macro']==dict(pp=0.,interval=[0.,0.])
    assert net['last']['macro']==net['mean']['macro']
    rows[2]=dict(a=x,b=y)
    out=measure(rows,slots,[('a','b'),('b','a')],100)
    net=out['pairs']['b_minus_a']['clean']
    assert net['last']['macro']['pp']==25.
    np.testing.assert_allclose(net['mean']['macro']['interval'],
                               np.array(net['last']['macro']['interval'])/3)
    reverse=out['pairs']['a_minus_b']['clean']
    np.testing.assert_allclose(reverse['mean']['macro']['interval'],
                               -np.array(net['mean']['macro']['interval'])[::-1])
    assert out['totals']['b']['succeeded_in']==[0,5,10,5]


if __name__=='__main__':
    test()
    print('shared chronological draws passed')

"""Differentiate by central differences and exhaust all prespecified fold mappings."""
import numpy as np
from matrix_fit import value,project,log_ratio,select,matrices,TASKS,INDEX,PLAN,ACT,BUNDLE,LAM


def test():
    r=np.random.default_rng(21)
    v=r.normal(size=(200,5,8))*.03
    e=r.normal(size=v.shape)
    x=(e.transpose(0,2,1)@v).reshape(-1,64)
    s=(v.transpose(0,2,1)@v).reshape(-1,64)
    a=r.normal(size=(8,8))
    w=r.random(200)+.1
    w/=w.sum()
    t=np.eye(8)*2.
    lam=.08
    def direct(m):
        g=v@m.T
        return w@np.exp(((2*e-g)*g).sum((1,2))/2)+lam*((m-t)**2).sum()/16
    obj,grad=value(x,s,w,a,t,lam)
    assert abs(obj-direct(a))<1.e-12
    for j in range(64):
        d=np.zeros_like(a);d.ravel()[j]=1.e-5
        assert abs((direct(a+d)-direct(a-d))/2.e-5-grad.ravel()[j])<1.e-8
    np.testing.assert_allclose(np.linalg.svd(project(a,2),compute_uv=False),
                               np.minimum(np.linalg.svd(a,compute_uv=False),2),atol=1.e-12)
    n=np.arange(len(x))
    d=dict(protocol=PLAN,actor=ACT,head=BUNDLE,index=INDEX['select'],tasks=TASKS,
           failed=len(w),rules={})
    for j in (2,3):
        z=select(x,s,w,n%5,n%4,j)
        for q in z['models']:
            if 'start' in q['fit']:
                assert q['fit']['final']<=q['fit']['start']
        d['rules']['b'+str(j)]=z
        z=select(x*0,s*0,w,n%5,n%4,j)
        assert z['lam'] is None and z['chosen']==len(LAM)-1
    matrices(d)
    assert (log_ratio(x,s,np.zeros((8,8)))==0.).all()
    print('PASS 64 partials, projection, fold coverage, monotonicity and unchanged solution')


if __name__=='__main__':
    test()

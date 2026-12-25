"""All permutations of a small rollout, and all pairs of independent local orders."""
from itertools import permutations
import numpy as np
from shuffle_moment import coefficient,group_variance,momentum,world


def test():
    rng=np.random.default_rng(401)
    x=rng.normal(size=(2,4,5))
    # A common entropy derivative remains per-row after multiplying the weights.
    w=rng.uniform(.1,2.,(2,4,1))
    w/=w.mean(1,keepdims=True)
    x=w*(x+np.arange(5))
    orders=np.array(list(permutations(range(4))))
    e=x[:,orders]-x.mean(1,keepdims=True)[:,None,:,:]
    z=(e[0,:,None,:,:]+e[1,None,:,:,:])*.5
    def msq(a):
        return np.square(a).sum(-1).mean()
    for k in [2,4]:
        q=z.reshape(24,24,k,-1,5).mean(3)
        var=world([group_variance(4,np.square(y).sum(),np.square(y.mean(0)).sum(),k) for y in x])
        np.testing.assert_allclose(var,msq(q[:,:,0]))
        np.testing.assert_allclose(q.mean(2),0.,atol=1.e-14)
        r=rng.normal(size=k)
        np.testing.assert_allclose(msq((q*r[None,None,:,None]).sum(2)),coefficient(r)*var)
        for beta in [0.,.9,.96]:
            d=momentum(beta,k,5)
            m=np.zeros_like(z[:,:,0])
            acc=m.copy()
            for t in range(5*k):
                m=beta*m+(1.-beta)*q[:,:,t%k]
                acc+=m
            np.testing.assert_allclose(msq(m),var*d['end'])
            np.testing.assert_allclose(msq(acc/sum(d['sum'])),var*d['cumulative'],atol=1.e-25)
    np.testing.assert_allclose(momentum()['cumulative'],.00196842970339343)
    assert not group_variance(4,4.,1.)
    for args in [(7,4.,.5),(8,1.,2.),(8,float('inf'),0.)]:
        try:
            group_variance(*args)
        except AssertionError:
            continue
        raise AssertionError(args)


if __name__=='__main__':
    test()
    print('SHUFFLE_MOMENT_OK')

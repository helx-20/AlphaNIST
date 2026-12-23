"""Check ranking ties, refit boundaries, shared draws and proposal moments."""
import numpy as np
from uniform_transfer import CUTS, SEEDS, SIZE, batches, record, reduce, span, tails, version


def test():
    p=np.array([.04,.10,.19,.29,.38])
    z=np.full(len(p),1/len(p))
    top=tails(z,p)
    np.testing.assert_allclose(top,np.broadcast_to(np.array(CUTS)[:,None],top.shape))
    q=np.array([.4,.2,.2,.1,.1])
    use=tails(q,p)
    np.testing.assert_allclose(use[0],[.25,0.,0.,0.,0.])
    np.testing.assert_allclose(use[1],[1.,.06/.29,.06/.29,0.,0.])
    perm=[3,2,0,4,1]
    np.testing.assert_allclose(tails(q[perm],p[perm]),use[:,perm])
    np.testing.assert_allclose(use@p,CUTS)
    # Known conditional hazards. Every group has an equal number of uniform starts.
    h=np.array([[10]*5,[5,0,0,0,0],[0,1,2,0,0]])
    base=reduce(z,p,h,top)
    flat=record(base,base)
    for name,cut in zip(('top1','top10'),CUTS,strict=True):
        np.testing.assert_allclose(flat[name],[cut]*3)
    np.testing.assert_allclose(flat['relative_second'],[1.]*3)
    other=record(reduce(q,p,h,use),base)
    np.testing.assert_allclose(other['expected'],[.26,.20,.06])
    np.testing.assert_allclose(other['top1'],[.05/.68,.25,0.])
    np.testing.assert_allclose(other['relative_second'][1],.5)
    observed=(h[1]+h[2])/h[0]
    truth=(observed@(p*p/q))/(observed@(p*p/z))
    np.testing.assert_allclose(other['relative_second'][0],truth)
    assert [version([2,5],t) for t in (1,2,3,5,6)]==[0,0,1,1,2]
    times=np.array([0,1,2,2,3,4,6])
    assert span(times,2,3,0)==(2,5,2)
    assert span(times,2,3,3)==(3,5,2)
    assert span(times,2,3,7)==(5,5,2)
    # One method changes just after t=2 and another after t=4. Their frontiers differ on the two ranks.
    u=np.arange(7)
    data=dict(when=times,slots=u,where=np.array([3,4,6]),safety=np.array([0,1,1]),
              birth=times[[3,4,6]],slot=u[[3,4,6]],terminal=times[[3,4,6]]+np.array([349,0,0]))
    common={s:(None,data) for s in SEEDS}
    laws={'one':([2],None,np.array([[0,5],[0,4]])),
          'two':([4],None,np.array([[0,6],[0,7]]))}
    blocks=list(batches(common,laws,0,6))
    assert [(d['first'],d['last']) for d,_ in blocks]==[(0,2),(3,4),(5,6)]
    assert [b.sum(1).tolist() for d,b in blocks]==[[8,0,2],[3,1,0],[1,1,0]]
    assert all(b.shape==(3,SIZE) for d,b in blocks)
    assert sum(x['dropped'] for d,b in blocks for x in d['ranks'])==2


if __name__=='__main__':
    test()
    print('uniform comparison checks passed')

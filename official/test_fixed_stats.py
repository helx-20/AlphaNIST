"""The five bank proportions must vary under a within-task only bootstrap."""
import numpy as np
from fixed_stats import grouped,draw,family,SEED


def run():
    slots=np.array([[1,1,2],[1,2,2]])
    y=np.repeat(np.array([[1,1,1],[-1,-1,-1]])[:,:,None],8,axis=-1)
    n,s=grouped(y,slots)
    assert n.tolist()==[2,1,1,2]
    z=draw(n,s,np.random.default_rng(SEED),201)
    u=np.random.default_rng(SEED).integers(0,4,(201,4))
    np.testing.assert_allclose(z,s[u].sum(1)/n[u].sum(1)[:,None])
    assert z[:,0].std()>.1
    d=family(y.mean((0,1)),z)
    assert d['rows']['mean']['se']>0 and d['defined']==9
    assert d['rows']['slope']['joint'] is None and d['acceleration'] is None
    x=np.arange(1.,9.)
    d=family(x,z*x*.05+x)
    for k,a in [('mean',4.5),('slope',1.),('shift',4.)]:
        np.testing.assert_allclose(d['rows'][k]['pp'],a)
    assert d['defined']==11 and d['acceleration'] and d['average']
    assert family(x,np.tile(x,(50,1)))['defined']==0
    print('FIXED_STATS_OK')


if __name__=='__main__':
    run()

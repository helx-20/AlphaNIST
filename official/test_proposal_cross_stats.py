"""Enumerate all lane patterns and compare closed forms with independent OLS."""
from itertools import product
import numpy as np
from proposal_cross_stats import ARMS,KEYS,differences,transform,intervals
from fixed_stats import grouped,draw


def run():
    assert ARMS==tuple('PSQT')
    for row in product((0,1),repeat=4):
        p,s,q,t=row
        x=np.tile(np.array(row,dtype=np.uint8),(8,1))
        a=differences(x)
        assert np.array_equal(a,np.tile([q-p,t-s,t-q-s+p],(8,1)).T)
    rng=np.random.default_rng(2240)
    y=rng.uniform(-10,100,(511,8,4))
    def independent(block):
        def stats(arm):
            return np.array([arm.mean(),np.polyfit(np.arange(1,9),arm,1)[0],
                             arm[4:].mean()-arm[:4].mean()])
        p,s,q,t=map(stats,block.T)
        return np.hstack([q-p,t-s,t-q-s+p])
    b=np.array([independent(r) for r in y])
    np.testing.assert_allclose(transform(y),b,atol=1.e-12,rtol=0)
    z=intervals(y[0],y[1:])
    sd=b[1:].std(0,ddof=1)
    crit=np.quantile(np.max(np.abs((b[1:]-b[0])/sd),1),.95)
    assert z['family']==z['defined']==9 and list(z['rows'])==list(KEYS)
    for i,k in enumerate(KEYS):
        r=z['rows'][k]
        np.testing.assert_allclose([r['pp'],r['se'],*r['joint']],
            [b[0,i],sd[i],b[0,i]-crit*sd[i],b[0,i]+crit*sd[i]],rtol=0,atol=1.e-11)
    y[:,:,3]=y[:,:,1]+y[:,:,2]-y[:,:,0]
    assert intervals(y[0],y[1:])['defined']==6
    x=np.zeros_like(y)
    assert intervals(x[0],x[1:])['critical'] is None
    # Denominator varies. Equal slot numbers from different banks remain separate.
    slots=np.array([[3,3,10,3],[3,1,3,1]])
    test=rng.integers(0,2,size=(2,4,32)).astype(bool)
    n,sums=grouped(test,slots)
    assert n.tolist()==[3,1,2,2]
    picked=np.random.default_rng(0).integers(0,4,(181,4))
    ids=np.array([[0,0,1,0],[3,2,3,2]])
    exact=np.stack([np.concatenate([test[ids==j] for j in p],axis=0).mean(0) for p in picked])
    assert np.array_equal(draw(n,sums,np.random.default_rng(0),len(picked)),exact)
    print('Four-arm identities, 511 OLS checks, nine joint contrasts and varying multiplicities passed')


if __name__=='__main__':
    run()

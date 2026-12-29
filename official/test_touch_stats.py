"""Compare every ordered pair of endings and an uncompressed, paired bootstrap."""
import numpy as np
import touch_stats as t


def test():
    assert t.p.group(88)==t.p.BANKS and all(t.p.group(a)==t.p.TWO for a in t.p.AGES[:-1])
    truth=np.arange(36).reshape(1,1,36)
    x=np.broadcast_to(np.stack([truth//6,truth%6,truth%6]),(3,2,5,36))
    z=t.signs(x[None])
    np.testing.assert_array_equal(z[0,...,3:],0)
    tab=t.p.tables(x)
    for i in range(6):
        for j in range(6):
            expect=[int(j==0)-int(i==0),int(i==2)-int(j==2),int(1<=i<=3)-int(1<=j<=3)]
            assert z[0,0,0,i*6+j,:3].tolist()==expect
    np.testing.assert_array_equal(tab['transfers']['MR_to_B'],2)
    rng=np.random.default_rng(442)
    for primary in (True,False):
        n,a,seed=(5,1,1052588) if primary else (2,4,1052524)
        y=rng.integers(0,6,(a,3,n,5,11))
        slots=rng.integers(0,5,(n,5,11))
        matrix=t.signs(y).mean(0)
        calc=t.compare(y,slots,primary,100)
        assert calc['seed']==seed and calc['family']==6 and calc['trials_per_point']==n*55
        rng2=np.random.default_rng(seed)
        v=np.zeros((100,6))
        for b in range(n):
            for k in range(5):
                ids=slots[b,k]
                keys=np.unique(ids)
                groups=[np.flatnonzero(ids==key) for key in keys]
                for row in range(100):
                    sample=rng2.integers(0,len(groups),size=len(groups))
                    members=np.concatenate([groups[j] for j in sample])
                    v[row]+=matrix[b,k,members].mean(0)*20/n
        np.testing.assert_allclose(t.draw(matrix,slots,100,seed),v,atol=1e-12)
        np.testing.assert_allclose([calc['items'][k]['pp'] for k in t.NAMES],matrix.mean((0,1,2))*100)
        np.testing.assert_allclose([calc['items'][k]['se'] for k in t.NAMES],v.std(0,ddof=1))
        y[:,2]=y[:,0]
        no=t.compare(y,slots,primary,100)
        assert not no['all_positive']['MR']
        for label in t.NAMES[:3]:
            assert no['items'][label]['joint'] is None
    print('TOUCH_PAIRED_OK')


if __name__=='__main__':
    test()

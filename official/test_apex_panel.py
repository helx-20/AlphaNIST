"""Check boundaries and compare the grouped bootstrap with explicit repeated trials."""
import numpy as np
import apex_panel as p


def check():
    ticks=np.array([1,2,5,6,32,33,375,375,18,10])
    kinds=np.array([1,2,2,3,3,3,3,5,4,0])
    np.testing.assert_array_equal(p.classify(kinds,ticks),[1,1,1,2,2,3,3,5,4,0])
    bad=kinds.copy()
    bad[1]=3
    try:
        p.classify(bad,ticks)
    except AssertionError:
        pass
    else:
        raise AssertionError('impossible early contact accepted')
    where=np.tile([0,1,1,1,2,2,3,4,4,8,9],(5,5,1))
    rng=np.random.default_rng(581)
    cells={m:rng.integers(0,6,size=where.shape) for m in p.CODES}
    got=p.compare(cells,where,100)
    assert got['family']==10 and got['seed']==979260
    rng=np.random.default_rng(979260)
    sims=np.zeros((100,5))
    for i in range(5):
        for j in range(5):
            ids=where[i,j]
            unique=np.unique(ids)
            outcomes=np.stack([cells[m][i,j] for m in p.CODES])
            for r,draw in enumerate(rng.choice(unique,(100,len(unique)))):
                sample=np.concatenate([np.flatnonzero(ids==x) for x in draw])
                sims[r]+=(outcomes[:,sample]==0).mean(1)*4
    z=[]
    for i,a in enumerate(p.CODES):
        for j,b in enumerate(p.CODES[:i]):
            col=got['items'][a+'_'+b]
            mu=((cells[a]==0).mean()-(cells[b]==0).mean())*100
            se=(sims[:,i]-sims[:,j]).std(ddof=1)
            np.testing.assert_allclose([mu,se],[col['pp'],col['se']],atol=1e-12)
            z.append(abs(sims[:,i]-sims[:,j]-mu)/se)
    np.testing.assert_allclose(np.quantile(np.max(z,axis=0),.95),got['critical'],atol=1e-12)
    identical=p.compare(dict.fromkeys(p.CODES,cells['A']),where,100)
    assert all(a['joint'] is None for a in identical['items'].values())
    print('Apex interval estimates, initial-state pairing and force clocks OK')


if __name__=='__main__':
    check()

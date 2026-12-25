"""Explicit cohorts, simultaneous contrasts, dropped batches and all gate outcomes."""
import numpy as np
from stream_order import arms
from stream_stats import normalize,product,summarize,aggregate,tag,PAIRS
from stream_evidence import compare,vector


def sample():
    # Two lanes meet twice. Some births change time and others align.
    q=dict(base=np.array([9.,180.,400.,750.]),quota=6,denominator=23)
    q['use']=np.array([[1,1,1,1],[1,0,0,0],[0,1,0,1],[0,0,1,0],[1,0,1,0],[0,1,0,1]],bool)
    q['id']=np.array([10,11,11,11,12,13])
    q['age']=np.array([32,40,35,52,101,67])
    q['weight']=np.arange(6)/4.+.2
    q['steps']=np.array([[8,22],[15,11],[25,19],[7,9],[11,13],[3,7]])
    q['vec']=np.c_[q['steps'].mean(1),[3,21,-1,11,7,5],[6,33,-3,9,13,6]]
    q['pred']=q['vec'][:,:2].copy()
    q['task']=np.array([3,4,4,4,0,2])
    return q


def check():
    q=sample()
    measure=vector(q)
    y=normalize(measure)
    np.testing.assert_allclose(y[:3],[20.,400./9,750./9])
    np.testing.assert_allclose(y[3:6],q['vec'][[0,1,4]].sum(0)/23.)
    v,z=product(y)
    for k,part in enumerate([1,2]):
        cost,full=y[0],y[part]
        direct=[(cost+d[0])*(full-d[part]) for d in y[3:].reshape(4,3)]
        direct.append(cost*full)
        np.testing.assert_allclose(z[k],[direct[a]-direct[b] for a,b in PAIRS])
        assert v[k]==direct[-1]
    r=compare(q,1,0)
    assert r[:,:2].tolist()==[[1.,1.],[1.,1.],[0.,0.],[1.,0.],[0.,1.]]
    np.testing.assert_array_equal(r[0,2:5],r[0,5:])
    u=sample()
    u.update(denominator=713,quota=12,base=q['base']*8)
    d=aggregate([q,u],0)
    assert d['openings']==736 and d['quota']==18 and d['union']==12 and d['reference']==81
    np.testing.assert_allclose(d['mean'],normalize(measure+vector(u)))
    assert d['changes']['windows_minus_global']['by_group']['raw'][0]==0.
    y=np.tile(measure,(3,96,1))
    assert summarize(y,0,150)['viable'] is None
    y[:,:,4]=0.
    assert summarize(y,0,150)['invalid']==151
    rng=np.random.default_rng(38)
    y=np.tile(measure,(3,96,1))*rng.uniform(.98,1.02,(3,96,17))
    y[...,4]=rng.integers(10,160,y.shape[:-1])
    y[...,5:]=rng.uniform(.85,1.15,(3,96,12))*np.tile([2.,11.,20.],4)
    shifts=np.array([[0,0,0],[0,5,20],[0,10,28],[0,20,-40.]])
    y[...,5:]+=shifts.ravel()
    for early in (0,16):
        s=summarize(y,early,750)
        assert s['family']==8 and s['viable']==['windows','tilt']
        assert s['scales']['adam']['worse']==[arms(early)[3]]
        mid=normalize(y.sum((0,1)))
        np.testing.assert_allclose(mid,s['mean'])
        assert not np.allclose(normalize(y).mean((0,1)),mid)
        alt=y.copy()
        alt[1]=np.delete(y[1],7,axis=0).mean(0)
        nc,nu=product(normalize(alt.sum((0,1))))
        for a,row in enumerate(PAIRS):
            k=tag(arms(early),*row)
            for j,m in enumerate(['raw','adam']):
                b=s['scales'][m]['differences'][k]['deletion']
                assert b[0]-1.e-9<=nu[j,a]/nc[j]<=b[1]+1.e-9
    y[...,2]=-y[...,2]
    assert summarize(y,0,100)['viable'] is None


if __name__=='__main__':
    check()
    print('Both product scales, unequal denominators, tied times, gates, missing totals and deletions passed')

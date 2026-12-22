import numpy as np
from prior_difficulty import label, summarize, contributions


def test_exclusion():
    ids=np.array([[10,10,10,31,31,71],[10,11,90,91,91,71],[12,11,74,71,31,52]])
    clean=np.ones_like(ids,bool)
    clean[0,[0,3]]=False
    clean[1,3:]=False
    group,n=label(ids,clean)
    assert (group[0,:3]==1).all() and group[1,0]==2
    assert (group[1,3:5]==0).all() and group[2,4]==2
    assert (group[0,3:5]==1).all() and group[1,-1]==1
    assert group[0,-1]==group[2,3]==2
    for seed,slot in np.ndindex(ids.shape):
        other=(ids==ids[seed,slot])&(np.arange(len(ids))[:,None]!=seed)
        assert n[seed,slot]==other.sum()
        assert group[seed,slot]==(0 if not other.any() else 1+int(not clean[other].all()))


def test_measure():
    # A slot with two different labels must always be resampled as a unit.
    ids=np.array([[[7,7,11,11]]])
    tags=np.array([[[1,2,0,0]]])
    c=np.zeros((1,1,4,2),bool)
    m=np.zeros_like(c)
    m[0,0,0]=True
    c[0,0,1]=True
    q=contributions(ids,tags,c,m,100)
    assert q['full']==dict(pp=0.,interval=[0.,0.])
    assert [g['pp'] for g in q['groups']]==[0.,25.,-25.]
    assert q['radius']==25.
    assert summarize(tags==2,c,m)==dict(per_pair=1,control=[0,0],method=[1,1],
                                        won=[0,0],lost=[1,1],net=[-1,-1])


if __name__=='__main__':
    test_exclusion()
    test_measure()
    print('PRIOR_DIFFICULTY_OK')

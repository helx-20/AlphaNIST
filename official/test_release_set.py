"""Check the two-step screen, unobserved positions and collisions at the observation boundary."""
import numpy as np
from release_set import single,masks,summary
from release_path import audit,drop


def test():
    np.testing.assert_allclose(drop(np.arange(10)),[sum(.00125**2*9810*j for j in range(1,32*t+1)) for t in range(10)])
    x=np.zeros((8,21),np.float32)
    p=np.zeros(13)
    p[12]=.39
    x[:6,14]=.39-drop(np.arange(1,7))/1000.
    x[6:,14]=.02
    x[7,7]=192
    item=audit(p,x,373)
    assert item['until']==6 and item['hit_step']==8 and item['dz']<.001
    x[2,7]=51.
    try:
        audit(p,x,373)
    except AssertionError:
        pass
    else:
        raise AssertionError('force above threshold earlier')
    n=np.array([1,2,3,2,2,2,2,3])
    i=n.cumsum()-n
    w=np.zeros((len(n),13))
    v=np.zeros((n.sum(),21))
    y=np.zeros((len(n),6),bool)
    for j,a in enumerate(n):
        v[i[j]:i[j]+a,14]=-drop(np.arange(1,a+1))/1000.
    y[:4,2]=True
    v[(i+n-1)[:4],7]=51
    y[4:,3]=True
    v[i[1],13]=.0201/1e3
    v[i[2]+1,14]-=.0201/1e3
    v[i[3]+1,12]=.0199/1e3
    r=single(dict(x=v,b=i,n=n,flags=y,p=w))
    assert r[:,0].tolist()==[0,0,0,1,1,1,1,1]
    a=np.repeat(r[:,None],4,axis=1)
    a[3,1,3]=3
    a[5,:,1]=1
    a[6,2,2]=0
    mask=masks(a)
    order=dict(drop=5,too_short=1,not_drop=2,force=2,exact=1,either=4,overlap=1,neither=1,oob=3)
    assert all(mask[k].sum()==v for k,v in order.items())
    q=summary(a,np.arange(8),np.array([1,2,3,4,5,4,6,7]),np.array([1,0,1,1,0,0,2,3]),n)
    assert q['force']['n']==2 and q['force']['slots']==1 and q['force']['wins_elsewhere']==1
    assert q['force']['old_force_same']==0 and q['force']['fail_ids']==[3]
    print('Free-fall reference, first-only end, tolerance, four controls, overlap and extra-slot win OK')


if __name__=='__main__':
    test()

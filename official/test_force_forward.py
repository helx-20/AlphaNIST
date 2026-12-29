import numpy as np
from force_forward import cross,profiles,table


def run():
    u=np.eye(3)
    p=np.full(3,1/3)
    z=cross(u,u,p)
    assert z['mass']==z['same']==1 and z['independent']==1/3
    r=cross(u,np.roll(u,1,axis=0),p)
    assert r['same']==0 and r['independent']==1/3
    a=np.array([[.1,.2,.6]]*3)
    v=cross(u,a,p)
    assert abs(v['same']-v['independent'])<1e-12
    v=cross(0*u,a,p)
    assert v['same'] is None and v['mass']==0
    x=np.array([[20,4,2,1,1,1,1,1],[11,2,2,2,2,0,1,1],[23,3,0,0,0,0,0,0]])
    z,m=profiles(x)
    np.testing.assert_allclose(z[0],[.25,0,0,0,.25])
    np.testing.assert_allclose(m[0],[1/6,0,0,0,1/6])
    assert not m[1:].any()
    p=np.tile(p/5,5)
    t=np.repeat(np.arange(5),3)
    s=table(t,np.tile(x,(5,1)),np.tile(x,(5,1)),{'C':(p,p)})
    assert s['minimum']==2 and s['completed']==45 and s['events']==[5,5,5,0,5]
    assert abs(sum(x['occurrence'] for x in s['laws']['C'])-1/3)<1e-12
    assert abs(sum(x['mixed'][0] for x in s['laws']['C'])-1/18)<1e-12
    print('independence, zero mass, time swaps, repeated-slot pairs and five-task totals checked')


if __name__=='__main__':
    run()

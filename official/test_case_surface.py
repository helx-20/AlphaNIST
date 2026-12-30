from case_surface import source_box,check_cloud
import numpy as np
import trimesh


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('accepted bad coordinates')


if __name__=='__main__':
    rng=np.random.default_rng(125)
    c=np.array([1.,1.43421078,2.0000007])
    x=rng.uniform(-.08,.08,(4096,3))
    y=x.astype(np.float32).view(np.uint32)
    q=((y+4096)&np.uint32(0xffffe000)).view(np.float32)
    raw=q.astype(float)*c.astype(np.float16).astype(float)*1000
    lo,hi=source_box(raw,c)
    exact=x.astype(np.float32).astype(float)*c*1000
    assert np.all((lo<=exact)&(exact<=hi))
    mesh=trimesh.creation.box(extents=(100,50,32))
    scale=np.ones(3)
    f=np.array([[.05,-.008,.01],[-.05,.01,-.008]]).astype(np.float16).astype(float)*1000
    assert check_cloud(mesh,f,scale)[0]>0.
    reject(lambda:check_cloud(mesh,f/2,scale))
    z=f.copy()
    z[0,0]+=.000001
    reject(lambda:source_box(z,scale))
    z=f.copy()
    z[1,0]=0.
    reject(lambda:check_cloud(mesh,z,scale))
    print('4096 products, true sites and 3 corruptions checked')

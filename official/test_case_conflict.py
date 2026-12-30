from case_conflict import *


def main():
    target=oriented(trimesh.creation.box(extents=[10.,10.,10.]))
    # One square face deep inside and one beyond the opposing face.
    moving=oriented(trimesh.creation.box(extents=[4.,2.,2.]))
    moving.apply_translation([6.,0.,0.])
    m=search(moving,target)
    assert abs(m['depth']-1.)<1.e-7
    assert m['region'][0]>m['region'][1]>0
    assert abs(winding(target,np.array([8.,0.,0.])))<1e-7
    moving.apply_translation([1.,0.,0.])
    assert search(moving,target) is None
    moving.apply_translation([1.,0.,0.])
    assert search(moving,target) is None
    for i in range(12):
        rot=trimesh.transformations.rotation_matrix(.17*i,[1.,-2.,.5])
        moving2=moving.copy().apply_translation([-2.,0.,0.]).apply_transform(rot)
        target2=target.copy().apply_transform(rot)
        assert abs(search(moving2,target2)['depth']-1.)<1.e-7
        assert search(moving.copy().apply_transform(rot),target2) is None
    print('witness, winding and rotations OK')


if __name__=='__main__':
    main()

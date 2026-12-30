import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import warp as wp
wp.config.enable_cuda=False
from phase_view import copy_sample


def test():
    wp.init()
    rng=np.random.default_rng(7098)
    for n in (1,23,2560):
        vals=rng.normal(size=(34,n,1,3)).astype('f')
        b=wp.empty((32,n),dtype=wp.vec3,device='cpu')
        ix=wp.zeros(1,dtype=wp.int32,device='cpu')
        for v in vals:
            arr=wp.array(v,dtype=wp.vec3,device='cpu')
            copy_sample(arr,b,ix)
        np.testing.assert_equal(b.numpy(),vals[:32,:,0])
        assert ix.numpy().item()==34
        ix.zero_()
        copy_sample(arr,b,ix)
        np.testing.assert_equal(b.numpy()[0],vals[-1,:,0])
        assert ix.numpy().item()==1
    print('32 ticks and overflow detection, 1/23/2560 lanes')


if __name__=='__main__':
    test()

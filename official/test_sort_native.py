"""Native contact sorting on small real Warp arrays, no simulator, training or GPU."""
from types import SimpleNamespace as Bag
import numpy as np
import warp as wp,torch
from newton._src.geometry.contact_sort import ContactSorter
from sort_contacts import FIELDS,validate

def test():
    wp.init()
    with wp.ScopedDevice("cpu"):
        n=127
        rng=np.random.default_rng(120991)
        for size in (n,n+23):
            for prop in (False,True):
                data={}
                keys=wp.array(rng.integers(0,200,size,dtype=np.int64),dtype=wp.int64)
                count=wp.array([n],dtype=wp.int32)
                s=ContactSorter(size,key_bit_count=24,pair_shape_index_bits=0,
                                per_contact_shape_properties=prop,allocate_simple_scratch=False,device='cpu')
                for i,k in enumerate(FIELDS):
                    t=wp.int32 if i in (0,1,9) else wp.vec3 if i in range(2,7) else wp.float32
                    if i>9 and not prop:
                        data[k]=None
                    else:
                        data[k]=wp.array(rng.integers(0,50000,(size,3) if t==wp.vec3 else size),dtype=t)
                cut=lambda a:np.zeros(0,dtype=np.float32) if a is None or not a.shape[0] else wp.to_torch(a)[:n].cpu().numpy().copy()
                before=[cut(data[k]) for k in FIELDS]
                s.sort_full(keys,count,**data,device='cpu')
                after=[cut(data[k]) for k in FIELDS]
                r=validate(cut(keys),cut(s._sort_indices),before,after,cut(s.sorted_keys_view))
                assert count.numpy()[0]==n and r['moved'] and r['same_key']
                for x,k in zip(before,FIELDS,strict=True):
                    assert x.tobytes()==cut(getattr(s,'_full_'+k+'_buf')).tobytes()
                print('VERIFIED',size,prop,r['moved'],r['same_key'])

if __name__=='__main__':
    test()

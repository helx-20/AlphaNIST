"""Exhaust all paired triples and distinguish repeated trials on one or several lanes."""
import numpy as np
from itertools import product
import mean_paths as a


def test():
    for n in range(1,6):
        for vals in product(range(3),repeat=n):
            q=np.asarray(vals)
            for m in (1,2,n):
                lanes=np.arange(n)%m
                g=a.groups(np.zeros_like(q),q,lanes)
                assert g['total']==(q==2).sum() and g['total']==g['single']+g['repeated']
                assert g['repeated']==g['same_slot_success']+g['repeat_timeout_only']+g['mixed_safety']
                off=on=0
                eq=0.
                for i in np.flatnonzero(q==2):
                    off+=int(((q==0)&(lanes!=lanes[i])).any())
                    on+=int(((q==0)&(lanes==lanes[i])).any())
                    if n>1:eq+=np.delete(q,i).tolist().count(0)/(n-1)
                assert g['other_lane_success']==off and g['same_lane_success']==on
                assert abs(eq-g['slot_success_equivalent'])<1.e-10
    y=np.array(list(product(range(3),repeat=3)),dtype=int)
    j=np.arange(len(y))
    out=a.one(j,y[:,0],y[:,1],j%5,y[:,2],j%2==0)
    assert np.all(out['all']==1)
    for i,v in enumerate(map(tuple,y)):
        assert out['matched'][v]==int(i%2==0) and out['other'][v]==int(i%2==1)
    print('all 27 outcome triples and 1089 timeout/repeat combinations passed')


if __name__=='__main__':test()

"""Check location, scale, time offsets, and one-ULP floor rounding."""
import torch

from test_seed_selection import reject
from update_spacing import LOW,NEAR,ends,moving


if __name__=='__main__':
    x=torch.zeros((4,8),dtype=torch.float64)
    y=x.clone()
    y[0,6]=1.
    y[2,:]=9.
    m=torch.tensor([True,True,False,False])
    s=torch.ones(8,dtype=x.dtype)
    v=moving((x,s),(y,s),s,m)
    assert v['kl']==v['mean_term']==v['mean_j7']==v['at_54k_scales']==.25 and v['std_term']==0.
    t=moving((x,s),(y,s*.5),s,m)
    assert t['mean_term']==1. and t['at_54k_scales']==.25 and t['std_term']>0
    assert moving((x,s),(x,s),s,m)['kl']==0.
    reject(lambda:moving((x,s),(x,s*0),s,m))
    reject(lambda:moving((x,s),(x,s),s,m&~m))
    lines=[f'AUDIT 32 [0] lr {LOW}',f'AUDIT 64 [0] lr {NEAR}',f'AUDIT 96 [0] lr {2*LOW}']
    first,r=ends(lines,LOW,3)
    assert first==LOW and r.tolist()==[NEAR,2*LOW,LOW]
    assert (r<=NEAR).sum()==2 and (r==LOW).sum()==1
    reject(lambda:ends(lines,LOW*.5,3))
    reject(lambda:ends(lines[::-1],LOW,3))
    print('UPDATE_SPACING_OK')

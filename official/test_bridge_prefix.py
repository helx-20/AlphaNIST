"""Exhaustively vary tied and unequal crossings, early terminals and post-switch drift."""
import numpy as np
from itertools import product
from bridge_prefix import audit,counts


def test():
    paths=[np.array(x,dtype='f') for i in range(1,5) for x in product((.1,.5,.7),repeat=i)]
    left,right=zip(*product(paths,repeat=2))
    n,m=(np.array([len(x) for x in q]) for q in [left,right])
    info=audit(n,np.concatenate(left),m,np.concatenate(right),.5)
    def hit(x):
        return next((i for i,y in enumerate(x,1) if y>.5),0)
    for j,(u,v) in enumerate(zip(left,right,strict=True)):
        t,s=hit(u),hit(v)
        r=min(t or len(u),s or len(v))
        k=next((i+1 for i in range(r) if u[i]!=v[i]),0)
        aligned=(t==s and (t>0 or len(u)==len(v)))
        assert info['old'][j]==t and info['new'][j]==s
        assert info['gap'][j]==k and info['prefix'][j]==r and info['aligned'][j]==aligned
        assert info['matched'][j]==(aligned and not k)
        assert info['peak'][j]==max(abs(u[i]-v[i]) for i in range(r))
    m1=counts(n%3,m%3,info)
    assert sum(sum(map(sum,z)) for z in m1['summary']['cross'])==len(n)
    print('PREFIX_OK',len(n))


if __name__=='__main__':test()

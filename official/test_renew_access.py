"""Checks for occurrence, rank truncation and both tie directions."""
import numpy as np
from renew_access import choices,classify


def main():
    ids=np.array([2,5,11,256,400])
    w=np.array([2,1,1,2,1],np.float32)
    z=np.array([4,4,2,1,1.],float)
    i,j,t=choices(ids,z,w,2)
    assert i.tolist()==[0,1,2,3,4] and j.tolist()==[1,2] and not t
    assert choices(ids,z,w,3)[2]==1
    assert choices(ids,z,w,0)[1].size==0
    rank=np.array([1,0,0,20,21,40,41,80,81])
    label=classify(np.arange(len(rank))==0,rank,np.array([33,32,35,120,40,40,50,60,350]))
    assert label.tolist()==[0,1,2,3,4,4,5,5,6]
    for birth in range(32):
        first=(birth+39)//8*8
        for length in range(1,351):
            assert (first<birth+length)==any(32<=t-birth<=128 for t in range(0,birth+length,8))
    print('rank, tie and time boundaries OK')


if __name__=='__main__':
    main()

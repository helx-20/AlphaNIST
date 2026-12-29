"""Check signs of transitions and cancellation of non-success exchanges."""
import numpy as np
from retry_contact_note import row


def test():
    for a in range(8):
        for b in range(8):
            x=np.zeros((8,8),dtype=int)
            x[a,b]=1
            win,lost,force,other,swaps,d=row(x)
            assert win==int(a!=0 and b==0) and lost==int(a==0 and b!=0)
            assert force==int(1<=a<=5 and b==0)-int(a==0 and 1<=b<=5)
            assert other==int(a>=6 and b==0)-int(a==0 and b>=6)
            assert swaps==int(1<=a<=5 and b>=6)-int(a>=6 and 1<=b<=5)
            assert int(sum(d))==0
    print('RETRY_CONTACT_OK 64 transitions')


if __name__=='__main__':
    test()

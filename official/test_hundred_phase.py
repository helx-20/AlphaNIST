"""Time boundaries, paired identities and persistence."""
import numpy as np
from hundred_phase import mode,persist,delta,code


def run():
    t=np.array([1,2,5,6,8,9,32,33,375,1,1,375,375,375])
    f=np.zeros((len(t),5),int)
    f[:9,1]=1
    f[t==375,4]=1
    f[[8,9,12],3]=1
    f[10,2]=1
    f[-1,0]=1
    x=mode(f,t)
    assert x.tolist()==[1,2,2,3,3,4,4,5,5,0,6,7,0,6]
    a=x.reshape(1,1,-1)
    b=a.copy()
    b[0,0,[1,6,10]]=0
    b[0,0,12]=4
    b[0,0,2]=7
    d=delta(a,b)
    assert (d['net'],d['rescued'],d['lost'])==(2,3,1)
    z=persist(np.stack([a,b,a]))
    assert z['all_failed']==9 and z['always_contact']==6 and z['mixed']==1 and z['always_first']==1
    assert code(88,'P',False)=='w88plain88' and code(92,'P',False)=='s92plain92'
    assert code(100,'MR',False)=='h100stayback100' and code(96,'M',True)=='c103stayfresh96'
    print('time bands, joint flags, recovery transitions, identities and persistence verified')


if __name__=='__main__':
    run()

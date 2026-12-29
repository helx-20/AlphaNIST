import numpy as np
from clock_offer import count

def run():
    rows=[]
    for n in (9,32,33,39,40,41,64,65,349,350):
        for coin in (False,True):
            prior=n-8 if coin else 0
            for length in (1,4,5,7,8,350-prior):
                for y in ([0,1,2] if length+prior==350 else [0,1]):
                    rows.append((n,coin,(n+length)%5,length,y,length==1))
    cols=[np.array(x) for x in zip(*rows)]
    out=count(*cols)
    ref=np.zeros((2,4,5,2,13),dtype=int)
    for n,coin,task,length,y,first in rows:
        before=n-8 if coin else 0
        band=0 if n<=32 else 1 if n<=39 else 2 if n<=64 else 3
        steps=sum(i>32 for i in range(before+1,before+length+1))
        flags=[1,y==0,y==1 and length<=8,y==1 and length>8,y==2,length,steps>0,steps,
               y==1 and steps==0,y==1 and steps>0,length+before>=n,y==1 and length<=4,y==1 and 5<=length<=8]
        ref[:1+int(first),band,task,int(coin)]+=flags
    np.testing.assert_array_equal(ref[0],out['all'])
    np.testing.assert_array_equal(ref[1],out['first'])
    print(len(rows),'reference clocks verified')


if __name__=='__main__':
    run()

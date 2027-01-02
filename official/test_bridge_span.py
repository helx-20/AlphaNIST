"""Compare the vectorized calculation with a direct per-episode loop."""
from bridge_span import *


def verify():
    rng=np.random.default_rng(287)
    lengths=rng.choice([1,2,3,4,5,8,9,32,33,34,120,375],20480)
    y=rng.integers(0,3,20480)
    scores=rng.choice(np.array([0,.01,.5,.8,1.],dtype='f4'),size=lengths.sum())
    scores[:50]=.5
    for k in (0.,.01,.5,.8,1.):
        direct=np.zeros((5,3,6),'i8')
        acts=np.zeros(5,'i8')
        hits=acts.copy()
        p=0
        for i,n in enumerate(lengths):
            v=scores[p:p+n]
            p+=n
            q=v>k
            task=(i%2560)//512
            acts[task]+=n
            hits[task]+=q.sum()
            left=n-np.argmax(q) if q.any() else 0
            j=0 if left==0 else 1 if left==1 else 2 if left<=4 else 3 if left<=8 else 4 if left<=32 else 5
            direct[task,y[i],j]+=1
        b,a,c=collect(y,lengths,scores,k)
        assert np.array_equal(direct,b) and np.array_equal(acts,a) and np.array_equal(hits,c)
        assert p==len(scores)
    print('HORIZONS_OK',len(lengths)*5)


if __name__=='__main__':verify()

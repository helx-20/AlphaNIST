import numpy as np
from shared_outcome import repeat,tally

rng=np.random.default_rng(140280)
for m in (0,1,2,4,8,21):
    for k in (2,4,6,8):
        for r in range(12):
            idx=rng.integers(0,1+r//3,size=m)
            y=rng.random((m,k))<r/11
            out=repeat(y,idx)
            z=[m,0,y.sum(),0,0,0,0.,0.]
            for i in range(m):
                b=[j for j in range(m) if i!=j and idx[i]==idx[j]]
                c=[j for j in range(m) if idx[i]!=idx[j]]
                if not b or not c: continue
                z[1]+=1
                for j in np.flatnonzero(y[i]):
                    z[3]+=1
                    for t in range(k):
                        if j==t: continue
                        z[4]+=1
                        z[5]+=int(y[i,t])
                        z[6]+=np.mean(y[b,t])
                        z[7]+=np.mean(y[c,t])
            assert np.allclose(z,out,rtol=0,atol=1.e-9)
            v=rng.integers(0,4,(1,1,m,k+1))
            d=tally(v,idx[None,None,:])
            for i in range(k):
                a=v[0,0,:,0]==0
                b=v[0,0,:,i+1]==0
                assert d['saved'][i]==int((~a&b).sum())
                assert d['lost'][i]==int((a&~b).sum())
print('216 explicit checks passed')

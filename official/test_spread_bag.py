"""Count all ordered pairs in small datasets. No simulated trajectories."""
import itertools
import numpy as np
from spread_bag import scores, quota, make, descriptor

def test():
    groups=list(itertools.product(range(4),repeat=5))
    h=[]
    expected=[]
    for sizes in groups:
        ids=np.repeat(np.arange(5),sizes)
        n=len(ids)
        h.append([n,*sizes[1:]])
        out=np.zeros(6)
        for i,j in itertools.permutations(range(n),2):
            if ids[i]!=0 and ids[j]==0:
                out[ids[i]]+=1
                out[0]+=1
        out[:5]/=max(n*(n-1),1)
        out[5]=sum(sizes[1:])/max(1,n)
        expected.append(out)
    q=scores(np.array(h))
    assert np.array_equal(q,expected)
    assert quota(np.array([.5,.5,0])).tolist()==[3,2,1]
    task=np.arange(len(q))%5
    tables=make(task,np.array(h))
    assert len(tables)==5
    for m in tables.values():
        row=descriptor(m,q,q)
        np.testing.assert_allclose(row['cross'],row['by88']['equiv'],rtol=1.e-12)
        assert row['by88']==row['by92']
        assert row['extra_slots']==sum(m>1)
        for j in range(6):
            v=np.repeat(q[:,j],m)
            assert abs(row['by88']['value'][j]-v.mean())<1.e-12
            check=1/(np.square(q[:,j]*m/(q[:,j]@m)).sum())
            assert abs(check-row['cross'][j])<1.e-9
    y=np.array([[1.,1.,0.,0.,0.,1.],[0.,0.,0.,0.,0.,0.]])*.5
    r=descriptor(np.ones(2,int),y,y[::-1])
    assert r['cross']==[None]*6 and r['by88']['equiv'][0]==1
    print('disagreement',len(groups),'allocation and exposure OK')

if __name__=='__main__':
    test()

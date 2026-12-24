"""Check deletion units, signed values, conservation and category accounting."""
import numpy as np
from fork_influence import diagnose,change,omit_batch


def tests():
    r=np.random.default_rng(731)
    pop=3840
    x=r.uniform(.1,4.,size=(4,5,4))
    x[:,:,0]+=20
    x[:,:,1]+=500
    x[:,:,3]-=2.5
    pairs=[]
    for t,block in enumerate(x):
        for j,row in enumerate(block):
            pairs.append([4*j+t,0,0,2,2*pop*row[2],2*pop*row[3],j%3])
    p=np.array(pairs)
    y=diagnose(x,p,pop)
    np.testing.assert_allclose(sum(b['net'] for b in y['parts'].values()),y['net'])
    np.testing.assert_allclose(change(x.mean((0,1))),y['net'])
    for t in range(4):
        for j in range(5):
            h=np.mean([np.delete(v,j,axis=0).mean(0) if i==t else v.mean(0) for i,v in enumerate(x)],axis=0)
            np.testing.assert_allclose(y['leave'][t][j],change(h),atol=1.e-12)
    for k,row in y['trim'].items():
        new=x.copy()
        ordered=sorted(p.tolist(),key=lambda z:-z[5])
        for i,*_ in ordered[:int(k)]:
            new[int(i)%4,int(i)//4,2:]=0.
        np.testing.assert_allclose(row['net'],change(new.mean((0,1))))
        new[:,:,2]=x[:,:,2]
        np.testing.assert_allclose(row['paid_cost'],change(new.mean((0,1))))
    p[:,6]=-1
    assert list(diagnose(x,p,pop)['parts'])==['unknown']
    p[0,6]=0
    try:
        diagnose(x,p,pop)
    except AssertionError:
        pass
    else:
        raise AssertionError('mixed missing and known endpoints')
    print('signed costs, endpoint sums, top omissions and equal-age paired block deletion passed')


if __name__=='__main__':
    tests()

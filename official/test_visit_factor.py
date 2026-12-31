"""Validate the full decomposition and derivative independently of matrix weights."""
import numpy as np
from itertools import permutations
from visit_factor import weights,FACES,stats,intervals
from visit_measure import measure


def main():
    keys,w=weights()
    # Signs, legal transitions and zero intercept invariance on every path.
    assert len(keys)==12 and w.shape==(12,4,12) and np.all(w.sum(2)==0)
    r=np.arange(len(keys))
    for path in w:
        for j,d in enumerate(path):
            assert (d!=0).sum()==2
            a,b=[np.array(keys[int(r[d==s][0])]) for s in [-1,1]]
            assert np.array_equal(b-a,np.eye(3)[(0,1,1,2)[j]])
            if j in (1,2):
                assert b[1]==j
    rng=np.random.default_rng(471)
    n=90
    q=[rng.uniform(.005,.4,n) for _ in range(3)]
    task=np.arange(n)%5
    length=rng.integers(1,351,(2,n))
    y=(rng.random((2,n))<.16).astype(int)
    cost=rng.uniform(20,100,n)
    pred=rng.uniform(.005,.4,n)
    scores=dict(cost=cost,predictD=pred,D=np.sqrt(pred/cost))
    ys=dict(P=q[0],H=q[2],D=pred)
    refs=dict(P=q[0],H=np.sqrt(q[2]/cost),D=scores['D'])
    ref=dict(n=n,methods={k:measure(task,v,ys[k],y,length)[2] for k,v in refs.items()})
    out=stats(task,q,scores,y,length,ref)
    def direct(u):
        a=[]
        def value(r,p,c):
            s=q[p]**(1/(1+r))*cost**(-.5*c)
            return measure(task,s,q[p],y,length,u)[0][2]
        p=value(0,0,0)
        for order in permutations('RQHC'):
            if order.index('H')<order.index('Q'):
                continue
            last=p
            row={}
            for j in range(4):
                t=order[:j+1]
                new=value(int('R' in t),int('H' in t)+int('Q' in t),int('C' in t))
                row[order[j]]=(new-last)*100/p
                last=new
            a.append([row[k] for k in 'RQHC'])
        return np.mean(a,axis=0)
    np.testing.assert_allclose(direct(np.ones(n)),out[0][:4],atol=1.e-12)
    for j in (0,7,15,26,49,73):
        u=np.ones(n)
        v=u.copy()
        u[j]+=1.e-4
        v[j]-=1.e-4
        np.testing.assert_allclose((direct(u)-direct(v))/2.e-4,out[1][j,:4],rtol=1.e-6,atol=1.e-8)
    a=intervals([out]*3,300)
    assert len(a['tests'])==36
    for name in FACES:
        np.testing.assert_allclose(a['tests']['108_'+name]['se'],a['tests']['mean_'+name]['se'])
    print('OK: 12 orderings, 24 derivatives, 36 joint intervals')


if __name__=='__main__':
    main()

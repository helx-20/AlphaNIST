"""Check temporal eligibility, residual bands, and paired cost normalisation."""
from itertools import combinations
import numpy as np
from fork_age_rank import Frame,TIME,PRICE,category,fit,replay,calibration,movements,batches
from fork_age_stats import evaluate,PAIR,report,matrix

def rejects(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('accepted invalid input')


def frame(t,k,points):
    x=[]
    for lane,age,base,common,score in points:
        u=[1.,lane+2.,3.] if t>=352 else [0.,0.,0.]
        x.append([lane,age,base,common,score+PRICE,1.,score,*u])
    return Frame(t,k,np.array(x,float).reshape(-1,10))


def test_time():
    fs={t:frame(t,0,[]) for t in TIME}
    fs[344]=frame(344,1,[(0,8,1,1,7),(1,32,0,1,3)])
    fs[352]=frame(352,1,[(0,16,0,1,7),(1,40,1,1,3),(2,64,0,0,1)])
    fs[360]=frame(360,1,[(2,72,1,1,3),(3,8,0,1,2)])
    fs[368]=frame(368,2,[(0,8,1,1,6),(2,80,0,1,15),(3,16,1,1,6),(4,8,0,1,6)])
    fs[376]=frame(376,1,[(7,24,0,1,0)])
    fs[384]=frame(384,1,[(9,48,0,1,-1)])
    fs[392]=frame(392,1,[(8,48,1,1,5)])
    fs[400]=frame(400,1,[(7,48,1,1,12)])
    fs[408]=frame(408,1,[(2,8,1,1,4)])
    group=list(fs.values())
    tape=dict(x=np.concatenate([f.v for f in group]),clocks=np.array([[[f.size,f.k] for f in group]]))
    chosen=list(batches(tape))
    assert len(chosen)==1
    assert category(np.array([8,31,32,63,64,128])).tolist()==[0,0,1,1,2,2]
    coeff=np.array([[1.,1.],[1.,1.],[2.,1.],[4.,1.]])
    raw=replay(chosen[0],coeff)
    use,ids,age,totals=raw
    assert use[0,:3].tolist()==[False,True,False]
    assert use[2,:3].tolist()==[True,False,False]
    assert use[5,:5].tolist()==[False,False,True,False,True]
    assert use[0,5:9].tolist()==[True,False,True,False]
    assert movements(raw,5,0)==[4,2,0,2,1]
    study=fit(chosen)
    assert study['fringe']==6
    for gate in study['coeff']:
        assert gate[5]==gate[1]/gate[2] and gate[6]==1.
    wrong=tape['x'].copy()
    wrong[2:,8:]*=1.e6
    test=replay(list(batches(dict(tape,x=wrong)))[0],coeff)
    np.testing.assert_array_equal(use,test[0])
    np.testing.assert_allclose(test[-1][:,1:],1.e6*totals[:,1:])
    broken=fs.copy()
    broken[352]=frame(352,1,[(0,16,1,1,7),(1,40,0,1,3)])
    rejects(lambda:replay(list(broken.values()),coeff))
    rejects(lambda:frame(368,1,[(1,8,1,1,8),(1,16,0,1,2)]))
    rejects(lambda:frame(368,1,[(1,7,0,1,8)]))
    rejects(lambda:frame(368,1,[(1,8,1,0,8)]))
    rejects(lambda:replay(group[1:],coeff))
    rejects(lambda:replay(group,coeff*0))


def test_exhaustive():
    rng=np.random.default_rng(122)
    for _ in range(32):
        beta=rng.uniform(.25,1.5,(4,2))
        fs=[frame(t,0,[]) for t in TIME[:-1]]
        z=rng.integers(-10,10,size=8)
        age=rng.integers(8,129,size=8)
        order=np.argsort(-z,kind='stable')[:2]
        base=set(i for i in order if z[i]>0)
        common=base|{4,5}
        last=frame(408,2,[(i,int(a),int(i in base),int(i in common),s) for i,(a,s) in enumerate(zip(age,z))])
        use,_,_,_=replay(fs+[last],beta)
        for i,row in enumerate(use):
            if i%3==0:
                assert set(np.flatnonzero(row))==base
                continue
            co=beta[[0]*len(age)] if i%3==1 else beta[1+category(age)]
            score=(z+PRICE)*co[:,0]-PRICE*co[:,1]
            valid=common if i<3 else set(range(8))
            oracle=max(sum(score[j] for j in u) for n in range(3) for u in combinations(valid,n))
            assert abs(score[row].sum()-oracle)<1.e-9


def test_edge():
    h=np.array([-1.,0.,1.,2.,3.,4.])+PRICE
    s=np.ones(6)
    m=np.column_stack(([8,32,63,64,84,127],h,s,h+2.,2*s))
    x=calibration(m,[2.,3.,4.],True)
    assert x[:,:,0].sum(1).tolist()==[2.,1.,1.,1.,1.]
    np.testing.assert_allclose(x[:,:,5],(2-PRICE)*x[:,:,0])
    rejects(lambda:calibration(m,[2.,3.,4.]))
    a=np.ones((512,24,9))
    a[:,:,0]=12
    a[2:4,:,0]=14
    a[4:,:,0]=18
    a[::2,:,2]=0
    a[:,:,4]=24
    assert matrix(a).shape==(12288,5)
    a[0,1,4]=23
    rejects(lambda:matrix(a))


def test_stats():
    q=np.random.default_rng(71).uniform(.1,2.,(192,23))
    q[:,:5]=[100.,300.,800.,900.,150.]
    q[0,5:]=np.arange(18)
    value,gap=evaluate(q)
    for i,(l,r) in enumerate(PAIR):
        for a in range(2):
            def val(b):
                d,g,h=q[0,5+3*b:8+3*b]
                v=8+a
                return (3+d/150)*(v-(g,h)[a]/150)/(3*v)-1
            assert abs(val(l)-value[0,l,a])<1.e-12
            assert abs(val(l)-val(r)-gap[0,i,a])<1.e-12
    q[:,8:11]=q[:,5:8]
    a=report({'72':dict(measure=q),'80':dict(measure=q)})
    assert a['defined']==20 and a['results']['72']['rows']['common_pool-base']['raw']['joint'] is None


if __name__=='__main__':
    test_time()
    test_exhaustive()
    test_edge()
    test_stats()
    print('proposal timing, warm-up, boundaries, paired costs and degenerate intervals OK')

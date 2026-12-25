"""Enumerate small assignment problems and explicit leave-one-out counterfactuals."""
from itertools import product,combinations
import numpy as np
from fork_timing import Panel,ordered,pick,total,bound,study,features,labels,Learner,SHAPE


def brute(xs,k,fixed=None,fill=False):
    options=[]
    for x,cap in zip(xs,k,strict=True):
        use=ordered(x.score,x.legal)
        c=[list(choose) for n in ( [cap] if fill else range(cap+1) ) for choose in combinations(use,n)]
        options.append(c)
    best=0.
    for choice in product(*options):
        ids=[i for x,p in zip(xs,choice) for i in x.ids[p]]
        if len(ids)!=len(set(ids)):
            continue
        if fixed is not None and sorted(ids)!=sorted(fixed):
            continue
        best=max(best,float(total(xs,choice).sum()))
    return best


def test_match():
    rng=np.random.default_rng(5119)
    for case in range(240):
        xs=[Panel(np.arange(5),np.full(5,32+8*t),rng.integers(-4,8,5).astype(float),
                  rng.random(5)<.8,int(rng.integers(0,3))) for t in range(3)]
        g=pick(xs)
        ids=[int(i) for x,p in zip(xs,g) for i in x.ids[p]]
        data=study(xs,np.full(SHAPE,2.))
        for name,cap,subset,fill in [('t',[x.cap for x in xs],ids,False),
                                      ('f',[x.cap for x in xs],None,False),
                                      ('tf',list(map(len,g)),ids,True),
                                      ('ff',list(map(len,g)),None,True)]:
            expected=brute(xs,cap,subset,fill)
            assert expected==data[name],(case,name,expected,data)
    # Only an early replacement allows the same two names to move both ways.
    ids=np.arange(3)
    def view(values):
        return Panel(ids,np.full(3,40),np.array(values,float),np.ones(3,bool),1)
    xs=[view([6,5,0]),view([20,0,4])]
    result=study(xs,np.zeros(SHAPE))
    assert (result['g'],result['t'],result['f'])==(10.,10.,25.)
    a,b=view([6,5,1]),view([20,3,2])
    result=study([a,b],np.zeros(SHAPE))
    assert (result['g'],result['t'],result['f'])==(9.,25.,25.)
    # Keeping the same two can move one to an unused later time.
    result=study([a,view([9,0,0])],np.zeros(SHAPE))
    assert result['under']==1 and result['t']==9 and result['tf']==6
    assert result['f']==14 and result['ff']==6
    assert pick([view([4,4,3])])[0].tolist()==[0]


def test_decisions():
    rng=np.random.default_rng(1098)
    learner=Learner()
    for case in range(300):
        n=32
        low=(8,32)[case%2]
        age=rng.integers(0,140,n)
        ids=(192-age)*4096+np.arange(n)
        x=Panel(ids,age,rng.integers(-8,11,n).astype(float),
                (age>=low)&(age<=128)&(rng.random(n)<.8),int(rng.integers(0,6)))
        new=rng.random(n)<.1
        after=np.where(new,0,age+8)
        later=(200-after)*4096+np.arange(n)
        # Newly eligible openings can enter at the next check.
        legal=(x.legal|(age<low))&(after>=low)&(after<=128)
        original=ordered(x.score,x.legal)[:x.cap]
        y=Panel(later,after,rng.integers(-8,11,n).astype(float),
                legal&~np.isin(later,ids[original]),int(rng.integers(0,6)))
        raw,truth=labels(x,y)
        for idx,val in zip(raw,truth):
            missed=raw[raw!=idx][:x.cap]
            rivals=legal&~np.isin(later,ids[missed])&(later!=ids[idx])
            top=ordered(y.score,rivals)
            target=0.
            if y.cap and ids[idx]==later[idx] and legal[idx]:
                bar=0. if len(top)<y.cap else y.score[top[y.cap-1]]
                target=max(0.,y.score[idx]-bar)
            assert target==val,(case,idx,target,val)
        learner.add(x,y)
    table=learner.estimate()
    for i,j in product(range(17),range(7)):
        count=learner.count[:,j].sum()
        prior=learner.mass[:,j].sum()/count if count else 0.
        assert table[i,j]==(learner.mass[i,j]+64.*prior)/(learner.count[i,j]+64)
    x=Panel(np.arange(8),np.full(8,128),np.array([4,2,1.25,1,.8,.5,.4,0]),np.ones(8,bool),4)
    assert features(x,np.arange(7))[1].tolist()==[6,5,4,3,2,1,0]
    assert not Learner().estimate().any()
    # There is no next clock at the window boundary.
    assert total([x],pick([x],np.full(SHAPE,50.))).sum()==8.25


if __name__=='__main__':
    test_match()
    test_decisions()
    print('FORK_TIMING_OK')

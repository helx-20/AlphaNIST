import numpy as np
import torch
from drift_plan import draw,plan,rounded,RULES,FIELDS
from light_split import plan as light
from tree_split import plan as wide


def run():
    rng=np.random.default_rng(259)
    gen=torch.Generator().manual_seed(1221)
    n=2560
    task=np.broadcast_to(np.arange(n)%5,(6,n)).copy()
    age=rng.integers(0,80,size=task.shape)
    score=rng.random(size=(*task.shape,2),dtype=np.float32)
    score[1]=.75
    age[2,task[2]==0]=0
    age[3,:-350]=0
    result=plan(task,age,score)
    rows=result['tickets']
    assert len(RULES)==7 and rows.shape[1]==len(FIELDS)
    assert np.array_equal(rows,plan(task,age,score)['tickets'])
    assert (rows[:,1][1:]>=rows[:,1][:-1]).all()
    for r in range(len(task)):
        for a,f,j in ((0,wide,1),(1,light,0),(2,light,1)):
            p=f(torch.tensor(task[r]),torch.tensor(age[r]),torch.ones(n),
                torch.tensor(score[r,:,j]),gen)
            issued=np.bincount(p.src[p.owner].numpy(),minlength=n)
            assert np.array_equal(issued,result['assigned'][a,r])
        for t in range(5):
            for a in range(7):
                part=rows[(rows[:,1]==r)&(rows[:,2]==t)&(rows[:,0]==a)]
                if not len(part):
                    assert a>=4 or result['pools'][r,t].min()==0
                    continue
                lane,ticket,ordinal,fan,size,draw_id=part[:,3:].T
                assert (age[r,lane]>0).all() and (task[r,lane]==t).all()
                assert len(part)==(size[0] if a>=4 else 20)
                assert (size==size[0]).all() and np.array_equal(draw_id,np.arange(len(part)))
                assert np.ptp(np.bincount(ticket,minlength=size[0]))<=1
                if a:
                    extra=result['assigned'][min(a-1,2) if a<=4 else a-2,r,lane]
                    assert np.array_equal(fan,1+extra) and ((ordinal>0)&(ordinal<fan)).all()
    for t in range(5):
        z=result['assigned'][2:,task==t].sum(1)
        assert z[0]>0 and np.ptp(z)==0
    assert np.array_equal(rounded(np.ones(5),3),[1,1,1,0,0])
    assert np.array_equal(rounded(np.array([0.,.0001,1.]),7,linear=True),[0,0,7])
    assert np.array_equal(rounded(np.array([.1,.2,.3]),0),[0,0,0])
    assert len(rounded(np.empty(0),0))==0
    assert draw(np.zeros(0,int),None,20,rng)==[]
    assert plan(task,age*0,score)['tickets'].shape==(0,len(FIELDS))
    for bad in [np.nan,-1,1.1]:
        s=score.copy()
        s[0,0,0]=bad
        try:
            plan(task,age,s)
        except AssertionError:
            pass
        else:
            raise AssertionError('invalid score')
    print('DRIFT_PLAN_OK',np.bincount(rows[:,0]).tolist())


if __name__=='__main__':
    run()

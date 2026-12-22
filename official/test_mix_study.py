"""The screen records each draw share separately from its corrected weight."""
from mix_study import SLATE,CONFIG,SEEDS,BANKS,traffic,nominate
from joint_reset import JOINT
from search_trial import Trial


if __name__=='__main__':
    assert CONFIG==JOINT and SEEDS==[106,108] and BANKS==list(range(2460000,2460400,100))
    x=dict(draws=[5,4,3,2,1],weighted_draws=[1]*5,weighted_steps=[1,2,3,4,5])
    r=dict(ranks=[dict(history=[x]),dict(history=[x,x])],by_task=[[j] for j in range(1,6)],
           total=dict(steps=15))
    t=traffic(r)
    assert t['draws'][0]==t['weighted_steps'][4]==t['steps'][4]==1/3
    assert t['weighted_draws']==[.2]*5
    for m in SLATE:
        for s in [66,966,*SEEDS]:
            t=Trial(m,s,128 if s==966 else 1000)
            assert t.arm=='control' and t.entropy==0
    counts=dict.fromkeys(SLATE,90)
    assert nominate(dict(counts,ordinary=90))[1] is None
    assert nominate(dict(counts,ordinary=89))[1]=='jointcost'
    assert nominate(dict(counts,ordinary=89,bytask=91))[1]=='bytask'
    print('MIX_STUDY_OK')

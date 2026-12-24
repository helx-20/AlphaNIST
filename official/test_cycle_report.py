import copy
import numpy as np
from cycle_report import check,details,REF,POP


def main():
    blank=dict(at=64,index=3001,reference=dict(count=REF,length=2200,weight=133.,variance=10.),
               eligible=0,drawn=32000,forks=[],members=[],proof=[])
    x=check(blank)[0]
    assert x[0]==2200/REF and x[1]==10./REF and (x[2:]==0).all()
    r=copy.deepcopy(blank)
    r.update(eligible=2,forks=[[1,2,0,1.,3,7,-10.,5.],[3,4,1,2.,7,13,50.,12.]],
             members=[[1,1,1,1],[1,1,1,1]])
    z=check(r)[0]
    assert (z[2:6]==15./POP).all() and (z[6:]==40./POP).all()
    h=details([blank,r])
    assert h['empty']==1 and h['eligible']==2 and h['all_chosen']==2
    assert np.array(h['overlap']).sum()==32 and h['union']==h['intersection']==2
    assert h['groups']['random']['by_task'][0]['g']==-10.
    assert h['groups']['duration']['d']==15.
    for bad in [dict(eligible=1),dict(members=[[1,0,1,1],[1,1,1,1]]),
                dict(forks=[r['forks'][0]]*2),dict(at=128)]:
        try:
            check(dict(r,**bad))
            raise ValueError('invalid rows allowed')
        except AssertionError:
            pass
    print('missing candidates, untrimmed gains, task totals and overlaps passed')


if __name__=='__main__':
    main()

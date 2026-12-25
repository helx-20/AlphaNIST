"""Check joint reallocation by scalar loops, strata deletion and equivalent midpoint sums."""
from pathlib import Path
import sys
import numpy as np
from quota_explore import CAPS,PLANS,analyze,changes,omit

def main():
    rng=np.random.default_rng(55)
    a=rng.uniform(1.,3.,(2,4,32,12))
    a[...,3:6]=a[...,3:6].cumsum(-1)
    drop=omit(a)
    for n,(k,t,j) in enumerate(np.ndindex(*a.shape[:-1])):
        x=a.mean(axis=2)
        x[k,t]=np.delete(a[k,t],j,axis=0).mean(0)
        np.testing.assert_allclose(x.mean(0),drop[n],rtol=1.e-13)
    plans=PLANS+((0,24,48,96),(24,24,24,24),(0,0,0,0))
    cost,selected,_=changes(drop,plans)
    assert cost.shape==(256,len(plans),2)
    assert np.all(cost[:,-1]==0.)
    for k,row in enumerate(drop):
        c,v1,v2=row[:,:3].mean(0)
        for j,plan in enumerate(plans):
            d,g,h=0.,0.,0.
            for t,cap in enumerate(plan):
                if cap==0:
                    assert not selected[k,j,t].any()
                    continue
                i=CAPS.index(cap)-1
                d+=row[t,3+i]/4.
                g+=row[t,6+i]/4.
                h+=row[t,9+i]/4.
            for scale,(v,gain) in enumerate(((v1,g),(v2,h))):
                truth=100.*((c+d)*(v-gain)/(c*v)-1.)
                assert abs(truth-cost[k,j,scale])<1.e-10
    if len(sys.argv)>1:
        q=analyze(Path(sys.argv[1])/'expand76formal.json')
        assert q['copies']==[24576,30720,24576,30720]
        np.testing.assert_allclose(q['extra_steps'],[659509.5,659652.5,563099.5,684322.5],rtol=0.,atol=1.e-7)
        assert not np.array(q['by_age_task'])[0,2].any()
        assert not np.array(q['by_age_task'])[1,1].any()
        np.testing.assert_allclose(q['cost_pct'][:3],
                [[-.3740,-.1103],[-.5256,-.1394],[-.5058,-.1714]],atol=.00005,rtol=0.)
    print('quota checks passed')

if __name__=='__main__':
    main()

"""Check the time partition, no-lookahead prior and exact proposal moments."""
import numpy as np

from pool_forecast import cohort,evaluate,proposal,priors,forecast


def run():
    early,late=cohort(np.array([0,15650,15651,15999,16000,31650,31651,32000]),32000)
    assert np.flatnonzero(early).tolist()==[0,1] and np.flatnonzero(late).tolist()==[4,5]
    tasks=np.arange(100)%5
    n=np.arange(100)%10+2.
    x=np.ones(100)
    p=x/100
    r=proposal(x)
    risk=np.repeat([.1,.2,.3,.4,.5],20)
    q=proposal(risk)
    early=np.stack([n,x,0*x,100*n])
    late=np.stack([n,x,0*x,105*n])
    out=evaluate(early,late,(tasks,risk,p,q))
    assert out['candidates']['linear']['ratio_to_logged']==1.
    assert abs(out['candidates']['uniform']['step_ess_fraction']-1.)<1.e-10
    assert out['candidates']['root']['top1']==out['candidates']['linear']['top1']
    same=forecast(late,risk,p,r,r,tasks)
    assert abs(same['raw_per_10k']-same['effective_failures_per_10k'])<1.e-10
    a,b,c=priors(n-2,(n>=3).astype(float),risk)
    assert (a[n==2]==b[n==2]).all()
    assert (b>=0).all() and (b<=1).all() and c>0
    print('POOL_FORECAST_OK')


if __name__=='__main__':
    run()

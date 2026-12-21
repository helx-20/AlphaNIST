"""Check joint paired draws against separate paired slot bootstraps."""
import json
import numpy as np
from light_curve import delta
from light_history import bootstrap,curve_summary
from matched import compare


def check():
    rng=np.random.default_rng(109)
    slots=np.repeat(np.arange(6),[1,2,3,4,5,6])
    slots=np.stack([rng.permutation(slots) for _ in range(5)])
    start=(rng.random(slots.shape)<.7).astype(int)
    same=curve_summary(start,[start]*6,[start]*6,slots)
    assert same['width_pp']==0
    assert same['late_minus_first']['gap']['macro']['interval']==[0.,0.]
    assert same['curves']['method_vs_ordinary'][-1]['simultaneous']==[0.,0.]
    t=[(rng.random(slots.shape)<r).astype(int) for r in (.3,.5,.7,.8,.75,.93)]
    c=[(rng.random(slots.shape)<r).astype(int) for r in (.3,.5,.7,.6,.4,.45)]
    result=curve_summary(start,c,t,slots)
    json.dumps(result,allow_nan=False)
    assert result['last']==[5000,6000]
    assert result['width_pp']>0 and result['points']==6 and result['replicates']==5000
    for i in range(len(t)):
        for key,ref in [('method_vs_start',start),('method_vs_ordinary',c[i])]:
            a=compare(ref,t[i],slots)['macro']
            b=result['curves'][key][i]
            for field in ('pp','interval'):
                np.testing.assert_allclose(a[field],b[field],atol=1e-12)
            radius=result['width_pp']
            np.testing.assert_allclose(b['simultaneous'],[a['pp']-radius,a['pp']+radius])
    for key,seq in [('method',t),('ordinary',c),('gap',[x-y for x,y in zip(t,c,strict=True)])]:
        old=delta(seq[0],(seq[-2]+seq[-1])/2,slots)
        new=result['late_minus_first'][key]
        for task,stats in old.items():
            for field in ('pp','interval'):
                np.testing.assert_allclose(stats[field],new[task][field],atol=1.e-11)
    # A column and its negative share resampled slots on every replicate.
    m=t[-1]-c[-1]
    d=bootstrap(np.stack([m,-m,2*m],axis=-1),slots)
    np.testing.assert_allclose(d[:,:,0],-d[:,:,1])
    np.testing.assert_allclose(2*d[:,:,0],d[:,:,2])
    alt=curve_summary(start,c,c,slots)
    assert alt['late_minus_first']['gap']['macro']['interval']==[0.,0.]
    assert alt['curves']['method_vs_start'][-1]['interval']!=[0.,0.]
    assert alt['curves']['method_vs_ordinary'][0]['simultaneous']==[-alt['width_pp'],alt['width_pp']]
    print('LIGHT_HISTORY_OK')


if __name__=='__main__':
    check()

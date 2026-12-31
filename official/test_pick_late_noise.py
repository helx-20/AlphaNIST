"""Independent two-factor contrasts, explicit repeated-slot resampling, and null data."""
import numpy as np
from pick_late_noise_stats import estimate,draw_by_task,decomposed,ORDER,SEED


def test():
    g=np.random.default_rng(887)
    y=g.integers(0,3,(5,5,9,16))
    ids=np.broadcast_to(np.array([1,7,7,9,9,9,11,13,17]),y.shape[:-1])
    q=estimate(y,ids,100)
    assert len(q['items'])==12 and len(q['direct'])==20
    z=(y==0).mean((0,1,2)).reshape(4,4)*100
    weights={'network':[.5,.5,-.5,-.5],'noise':[.5,-.5,.5,-.5],
             'total':[1,0,0,-1],'interaction':[1,-1,-1,1]}
    for name,m in weights.items():
        for t,c in [('early',[.5,.5,0,0]),('late',[0,0,.5,.5]),('change',[-.5,-.5,.5,.5])]:
            np.testing.assert_allclose(c@(z@m),q['items'][name+'_'+t]['pp'],atol=1.e-12)
    direct=np.zeros((100,16))
    rng=np.random.default_rng(SEED)
    for bank in range(5):
        for task in range(5):
            key=ids[bank,task]
            it=np.unique(key)
            for b,sample in enumerate(rng.choice(it,(100,len(it)))):
                rows=np.concatenate([y[bank,task,key==i] for i in sample])
                direct[b]+=(rows==0).mean(0)*4.
    np.testing.assert_allclose(direct,draw_by_task(y==0,ids,100).mean(0),atol=1.e-12)
    for name,values in decomposed(direct)[0].items():
        np.testing.assert_allclose(values.std(ddof=1),q['items'][name]['se'],atol=1.e-12)
    same=estimate(np.zeros_like(y),ids,100)
    assert same['critical'] is None and all(r['direction']=='undefined' for r in same['items'].values())
    for bad in (y+1,y[...,:15]):
        try:estimate(bad,ids,100)
        except AssertionError:pass
        else:raise AssertionError('unrecognized outcome')
    assert len(ORDER)==len(set(ORDER))==16
    print('Checked 16 inputs, 12 effects, both substitution orders, and 100 direct paired draws')


if __name__=='__main__':
    test()

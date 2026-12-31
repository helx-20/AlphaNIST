import numpy as np
from pick_repeat_stats import analyze,contrast,ORDER

def test():
    rng=np.random.default_rng(6500)
    ids=np.tile([0,1,2,2,2,3,3,4],(5,5,1))
    x=rng.integers(0,3,size=(*ids.shape,12))
    v=analyze(x,ids,200)
    assert v['family']==8 and v['slots']==125
    p={m+str(a):(x[...,j]==0).mean()*100 for j,(m,a) in enumerate(ORDER)}
    bag={k:h['pp'] for k,h in v['items'].items()}
    for axis in 'NS':
        for a in ('85','86'):
            key=axis+a
            assert abs(bag[key]-p['W'+key]+p['R'+key])<1e-10
        assert abs(2*bag[axis+'mean']-bag[axis+'85']-bag[axis+'86'])<1e-10
    assert abs(bag['scale']-bag['Smean']+bag['Nmean'])<1e-10
    old=(p['W85']-p['R85']+p['W86']-p['R86'])/2
    assert abs(bag['seed']-bag['Nmean']+old)<1e-10
    x[...,2:4]=x[...,:2]
    x[...,8:10]=x[...,6:8]
    assert 'scale' in analyze(x,ids,200)['zero']
    print('paired ages, scale, seed, repeated initial states and degenerate contrast passed')

if __name__=='__main__':test()

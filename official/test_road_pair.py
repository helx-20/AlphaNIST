"""Check transition accounting and all inferential signs independently."""
import numpy as np
from itertools import combinations
from road_pair import analyze,CODES,SEED,keys

rng=np.random.default_rng(42)
ix=np.tile([0,0,1,2,3,3,3,4,5,6,6,7],(5,5,1))
y,z=rng.integers(0,6,(2,5,5,12,5),dtype=np.int16)
reps=200
out=analyze(y,z,ix,reps)
assert out['family']==25 and out['slots']==200 and out['trials']==300
d=out['items']
mix=np.random.default_rng(SEED)
examples=np.zeros((reps,5))
for bank in range(5):
    for task in range(5):
        slots=ix[bank,task]
        delta=(z[bank,task]==0).astype(int)-(y[bank,task]==0)
        for i,pick in enumerate(mix.integers(8,size=(reps,8))):
            take=np.concatenate([np.nonzero(slots==k)[0] for k in pick])
            examples[i]+=4*delta[take].mean(0)
for j,m in enumerate(CODES):
    a=y[...,j]
    b=z[...,j]
    g=out['data'][m]
    assert ((a>0)&(b==0)).sum()==g['saved']
    assert ((a==0)&(b>0)).sum()==g['lost']
    assert ((a>0)&(b>0)).sum()==g['both']
    assert abs(examples[:,j].std(ddof=1)-d[m+'_success']['se'])<1.e-12
    for k,f in [('success',[0]),('force',[1,2,3]),('timeout',[5])]:
        assert abs(100*(np.isin(b,f).mean()-np.isin(a,f).mean())-d[m+'_'+k]['pp'])<1.e-12
for i,j in combinations(range(5),2):
    key=CODES[j]+'_'+CODES[i]
    assert abs((examples[:,j]-examples[:,i]).std(ddof=1)-d[key]['se'])<1.e-12
    assert abs(d[key]['pp']-d[CODES[j]+'_success']['pp']+d[CODES[i]+'_success']['pp'])<1.e-12
same=analyze(z,z,ix,100)
assert same['critical'] is None and all(x['joint'] is None for x in same['items'].values())
for bad in (-1,6):
    bad_y=y.copy()
    bad_y[0,0,0,0]=bad
    try:
        analyze(bad_y,z,ix,100)
    except AssertionError:
        pass
    else:
        raise AssertionError(bad)
print('25 contrasts, 200 relabelled draws, paired transitions and malformed codes passed')

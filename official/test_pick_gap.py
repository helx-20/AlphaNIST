import numpy as np
from pick_gap import analyze, contrasts, gap, SEED

# Unmatched repeats ensure that drawing rows instead of slots would fail.
rng = np.random.default_rng(68222)
slots = np.broadcast_to([2,2,3,4,4,4], (5,5,6)).copy()
y = rng.integers(0,3,(*slots.shape,3,2,4))
res = analyze(y,slots,100)
assert res['slots'] == 75 and res['family']==48
a = np.zeros((100,5,3))
b = np.zeros((5,3))
rng = np.random.default_rng(SEED)
for i in range(5):
    for j in range(5):
        h = (y[i,j]==0).astype(float)
        dif = (h[:,:,1,0]-h[:,:,1,1])-(h[:,:,0,0]-h[:,:,0,1])
        b[j] += 20*dif.mean(0)
        for t in range(100):
            pick = rng.choice(np.unique(slots[i,j]), 3)
            a[t,j] += 20*np.concatenate([dif[slots[i,j]==v] for v in pick]).mean(0)
for name, ind in [('all',range(5)),('plug',[4]),('others',range(4)),('plugMinusOthers',None)]:
    def sub(x):
        return x[...,ind,:].mean(-2) if ind is not None else x[...,4,:]-x[...,:4,:].mean(-2)
    for k, age in enumerate(('86','88','90','avg')):
        q = res['items']['R_'+name+'_'+age]
        f = lambda x: sub(x).mean(-1) if k==3 else sub(x)[...,k]
        np.testing.assert_allclose([q['pp'],q['se']],[f(b),f(a).std(ddof=1)],atol=1.e-11)
x = np.zeros((5,3,2,4))
x[4,0,1,0] = 1
s = contrasts(x)
for c in 'RPA':
    assert s[c+'_plug_86'] == 1 and s[c+'_others_avg'] == 0
    assert s[c+'_all_avg'] == .2/3 and s[c+'_plugMinusOthers_avg'] == 1/3
for z in (x[...,::-1,:],-x):
    np.testing.assert_allclose(list(contrasts(z).values()), -np.array(list(s.values())))
assert all(v == 0 for v in contrasts(x*0).values())
print('48 contrasts, 100 explicit clustered draws, model order and swapping noise verified')

"""Compare closed form PRESS, the angular split and replacement paths to explicit vector operations."""
import numpy as np
from subset_drift_note import parts, delta, predict


def explicit(x, y):
    errs = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        design = np.column_stack([np.ones(keep.sum()), x[keep]])
        beta = np.linalg.lstsq(design, y[keep], rcond=None)[0]
        pred = beta[0]+beta[1]*x[i]
        errs.append([np.square(pred-y[i]).sum(), np.square(y[keep].mean(0)-y[i]).sum()])
    a,b = np.sum(errs,0)
    return 1-a/b


def validate(x, y, w):
    r = np.linalg.norm(y, axis=1)
    g = y@y.T
    out = parts(g, x, w)
    z = y/r[:,None]
    v = [r[i]*r[j]*np.sum((z[i]-z[j])**2)/2 for i in range(len(x)) for j in range(i)]
    np.testing.assert_allclose(
        [out['pool'],out['angle'],out['vector'],out['magnitude']],
        [y.var(axis=0,ddof=1).sum()-w/8, np.mean(v), explicit(x,y), explicit(x,r)],
        atol=3.e-11,rtol=5.e-9)
    return out


rng = np.random.default_rng(97081)
for n in (6,13,26,96):
    for p in (1,7,39):
        for _ in range(4):
            x = rng.random(n)*1.e-5
            z = rng.normal(size=(n,p))
            a = validate(x, z, .026)
            b = validate(x, rng.random()*z+rng.normal(size=p), .017)
            u = delta(a,b)
            v = delta(b,a)
            np.testing.assert_allclose(list(u.values()),-np.array(list(v.values())),atol=1.e-12)
            np.testing.assert_allclose(a['pool']-b['pool'],sum(u.values()),atol=1.e-12)
for bad in ([1,1,1,1],[1,1,1,2]):
    try:
        predict(np.array(bad),np.eye(4))
    except AssertionError:
        continue
    raise RuntimeError('singular fold must fail')
print('96 vector and scalar fits, angular identities, swap symmetry, two non-estimable designs verified')

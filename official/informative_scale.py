"""Exploratory check. Compare deletion with uniform shrinkage at matched calibration means."""
import numpy as np
from informative_stats import features, ordered, DROP, AXES

SEED, DRAWS = 8426002, 10000
KEYS = tuple(f'{k}.{metric}' for k in DROP for metric in AXES)
TERMS = ('mean_gap', 'variance_gap', 'squared_bias_gap', 'mse_gap')


def calibrate(rows):
    d, x = features(rows)[-2:]
    if not (np.abs(x.mean(0)) > 1.e-12).all():
        raise ValueError('zero mean on calibration blocks')
    return (x-d).mean(0)/x.mean(0)


def compare(x, d, c, counts):
    """All blocks originally have unit weight. Counts index independent resampled positions."""
    n = counts.sum(1)[:, None]
    assert d.shape == x.shape == (counts.shape[1], len(c))
    assert (n >= 2).all() and (counts >= 0).all()
    dx, dd = (counts @ z/n for z in (x, d))
    vx, vd, vy = ((counts @ (z*z) - n*m*m)/(n-1.)
                  for z, m in ((x, dx), (d, dd), (x-d, dx-dd)))
    r = 1.-c
    change = r*dx-dd
    variance = vy-c*c*vx
    bump = (vd-r*r*vx)/n
    bias = dd*dd-r*r*dx*dx-bump
    # E*[resampled variance]= (n-1)/n times the unbiased sample variance.
    # E*[resampled U-product] is the square of the unweighted empirical mean.
    shift_var = -variance/n
    estimate = np.stack([change, variance, bias, variance+bias], axis=1)
    shift = np.stack([np.zeros_like(change), shift_var, bump, shift_var+bump], axis=1)
    return estimate, shift


def review(ten, slot):
    c = calibrate(ten)
    d, x = features(slot)[-2:]
    n = len(d)
    point, shift = compare(x, d, c, np.ones((1, n)))
    np.testing.assert_allclose(point[0, -1], ordered(d, x)-ordered((1.-c)*x, x),
                               rtol=1.e-10, atol=1.e-12)
    # Keep the calibration coefficients fixed throughout. No tuning on slot.
    picks = np.random.default_rng(SEED).integers(0, n, (DRAWS, n))
    freq = np.array([np.bincount(j, minlength=n) for j in picks], dtype=float)
    value, _ = compare(x, d, c, freq)
    err = value-point-shift
    se = err.std(0, ddof=1)
    assert np.isfinite(err).all() and (se > 0.).all() and se.size == 16
    critical = np.quantile(np.abs(err/se).max((1, 2)), .95)
    out = {}
    for j, k in enumerate(KEYS):
        fields = {}
        for i, term in enumerate(TERMS):
            y, e = point[0, i, j], se[i, j]
            fields[term] = dict(value=float(y), se=float(e), joint=[float(y-critical*e), float(y+critical*e)])
        out[k] = dict(coef=float(c[j]), full=float(x[:, j].mean()),
                      kept=float((x-d)[:, j].mean()), shrink=float(c[j]*x[:, j].mean()), **fields)
    return dict(critical=float(critical), seed=SEED, draws=DRAWS, items=out)

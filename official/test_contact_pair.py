"""Compare the vectorized matched analysis with explicit draws and a slot counter."""
import copy
import numpy as np
from contact_pair import ARMS, SEED, compare, match
from probe_stats import intervals


def direct(av):
    v = av.mean(axis=-3)
    r = {}
    for k, arm in enumerate(ARMS):
        r['moved_' + arm] = v[..., 1, k, 0] - v[..., 0, k, 0]
    for j, name in enumerate(('success', 'fewer_force')):
        diff = v[..., j]
        for kind, w in [('fixed', [-1,0,1,0]), ('dynamic', [0,-1,0,1]), ('difference', [1,-1,-1,1])]:
            host = diff @ w
            r[name + '_' + kind] = host[..., 1] - host[..., 0]
    return r


def assess():
    reps = 100
    ids = np.tile([2,2,4,7,7,7,8,9], (5,5,1))
    arr = np.random.default_rng(412).integers(0, 6, size=(2,4,4,*ids.shape))
    arr[0,0,0,0,0] = [1,0,0,2,0,3,4,5]
    arr[1,0,0,0,0] = [0,2,0,3,1,0,0,5]
    got = compare(arr, ids, reps)
    assert got['family'] == 10 and got['critical'] > 1
    rng = np.random.default_rng(SEED)
    vals = np.stack((arr == 0, (arr == 0) | (arr >= 4)), axis=-1)
    boot = np.zeros((reps,2,4,4,2))
    parts = np.zeros((2,4,4,4))
    for b in range(5):
        for t in range(5):
            key = ids[b,t]
            u = np.unique(key)
            y = vals[:,:,:,b,t]
            for j, picked in enumerate(rng.choice(u, size=(reps,len(u)))):
                idx = np.concatenate([np.flatnonzero(key == s) for s in picked])
                boot[j] += 4 * np.take(y, idx, axis=3).mean(axis=3)
            for s in u:
                z = ~y[:,:,:,key == s]
                left, right = (a.sum(axis=2) for a in z)
                common = z.all(axis=0).sum(axis=2)
                k = np.minimum(left, right)
                parts += np.stack((common,k-common,left-k,right-k),axis=-1).transpose(2,0,1,3)
    point = direct(vals.mean((3,4,5))*100)
    exp = intervals(point, direct(boot), tuple(point))
    for k in point:
        for term in ('pp','se','joint'):
            np.testing.assert_allclose(exp['items'][k][term], got['items'][k][term], atol=1.e-11)
    for name, a in zip(('fail','force'), parts, strict=True):
        np.testing.assert_array_equal(a, got[name])
    same = compare(np.stack((arr[0],arr[0])), ids, reps)
    assert same['critical'] is None and not np.asarray(same['fail'])[...,1:].any()
    bad = arr.copy()
    bad[0,0,0,0,0,0] = 6
    try:
        compare(bad, ids, reps)
    except AssertionError:
        pass
    else:
        raise AssertionError('invalid outcome code allowed')


def mismatch():
    cells = dict(age=89000, parent='a', dataset='s', copies=720, initial_lr=.1, initial_risk='b',
                 clock='a', entropy_on=1000, entropy_off=0, recovery=True)
    v = dict(at=89000, trials=102400, slots=37530, tasks=[], banks=[], codes=ARMS, ends=[], scale=1.,
             records=[dict(bank=1, seed=2, initial='tuple', slots=3)], manifest='c',
             training={m:dict(cells) for m in ARMS})
    other = dict(copy.deepcopy(v), runtime='cu126-warp12')
    match(v, other)
    for z in [other, other['training']['XA'], other['records'][0]]:
        for key in tuple(z):
            saved, z[key] = z[key], None
            try:
                match(v, other)
            except (AssertionError, TypeError):
                pass
            else:
                raise AssertionError(key)
            finally:
                z[key] = saved


if __name__ == '__main__':
    assess()
    mismatch()
    print('Matched two-host contrasts, overlap, null case and provenance rejection passed')

"""Summarize analytic conditional expectations by paired simulation pool, not by row."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from segment_pps import MODES,PIN

SHA='a8479bb25b02ea346fe0ddfc38a39f8689e5cbfc60b9813acbdc3c8f2bd12ed0'
SEED=971151


def read(raw):
    assert sha256(raw).hexdigest()==SHA
    a=json.loads(raw)
    assert tuple(a['methods'])==MODES and a['source']==PIN
    rr=a['rows']
    assert [(r['index'],r['rank']) for r in rr]==[(i,j) for i in range(978000,978096) for j in (0,1)]
    t=np.asarray([r['fields'] for r in rr])
    assert t.shape==(192,8,8) and np.isfinite(t).all()
    np.testing.assert_allclose(t[:,0,0],[r['energy'] for r in rr])
    np.testing.assert_allclose(t[:,0,1],[r['fail_energy'] for r in rr])
    np.testing.assert_allclose(t[:,0,2]*4,[r['fail_segments'] for r in rr])
    np.testing.assert_allclose(t[:,6,3],0.,atol=1.e-12)
    np.testing.assert_allclose(t[:,6,4],1.,atol=1.e-12)
    gap=t[:,5:7,0]/t[:,0:1,0]-np.stack([r['dual'] for r in rr])
    assert gap.min()>-1.e-11 and gap.max()<1.e-5
    return t,gap


def stats(t,draws=10000):
    # E[power] ratio over the complete two-card pool, common scale within card.
    e=t[:,:,0].reshape(96,2,len(MODES)).sum(1)
    v=e.sum(0)
    b=np.random.default_rng(SEED).multinomial(96,np.full(96,1/96),size=draws)@e
    d=v[1:]/v[0]
    ratios=b[:,1:]/b[:,:1]
    s=ratios.std(0,ddof=1)
    assert np.isfinite(ratios).all() and s.min()>0
    z=float(np.quantile((abs(ratios-d)/s).max(1),.95))
    table={}
    for j,k in enumerate(MODES):
        a=t[:,j]
        f=float(v[j]/v[0])
        h=float(s[j-1]*z) if j else 0.
        table[k]=dict(left=f,joint=[f-h,f+h],failed=float(a[:,1].sum()/v[0]),
                      included=float(a[:,2].mean()),mean_shift=float(a[:,3].mean()),
                      sd_ratio=float(a[:,4].mean()),max_correction=float(a[:,5].max()),
                      certain=float(a[:,6].mean()),floor=float(a[:,7].mean()))
    return dict(rows=table,draws=draws,seed=SEED,critical=z,pairs=len(e),family=len(d))


if __name__=='__main__':
    t,gap=read(Path(sys.argv[1]).read_bytes())
    d=stats(t)
    d.update(source=SHA,largest_gap=gap.max(0).tolist())
    print(json.dumps(d,allow_nan=False,indent=2))

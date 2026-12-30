"""Check exact finite-population conversion and all 48 held-out contrasts."""
import json
from pathlib import Path
import numpy as np
from repeat_drift import rows, costs, analyze, EIGHT, FIT, NAMES, PAIRS, COLS, check

# Plain trajectory lengths and second moments, including unequal task weights.
n=5
p=np.array([7.,7.,4.,6.,6.])/30
d=np.array([4,6,3,5,7])
i=np.repeat(np.arange(n),d)
t=np.arange(11,16)
moment=np.column_stack([t**2+9.,t**3+1.])
d=d/d.sum()
tables={k:np.roll(d,j%n) for j,k in enumerate(NAMES)}
v=moment[i]*(p[i]/d[i])[:,None]**2
x=rows((i,t[i],v,np.zeros(i.size,int)),tables)
m,c=costs(x)
expect={}
for j,(k,q) in enumerate(tables.items()):
    value=np.sum((p**2/q)[:,None]*moment,axis=0)
    np.testing.assert_allclose(m[0,j],np.r_[t@q,value],rtol=2e-14)
    expect[k]=np.r_[value,value*(t@q)]
assert len(set(PAIRS))==12 and len(COLS)==4
for j,(l,r) in enumerate(PAIRS):
    np.testing.assert_allclose(c[0,j],expect[l]/expect[r]-1,atol=2e-14)
print('finite population ok')
f=Path(__file__).with_name('repeatDrift114.json')
if f.is_file():
    assert check(f)=='f112c04a21d41c929acc7b9171f41c0dfbcf825c60d80a3064ff00b948aa56bf'
    a=json.loads(f.read_bytes())
    assert a['fit']==FIT and a['source']==EIGHT and a['arms']==list(NAMES)
    assert a['trials']==sum(row[0] for row in a['sums'])==162140
    b=analyze(np.asarray(a['sums']))
    assert b['passed']==a['passed'] and b['family']==a['family']==48
    np.testing.assert_allclose(b['critical'],a['critical'],rtol=1e-10)
    for k in b['estimates']:
        for col,z in b['estimates'][k].items():
            for metric,s in z.items():
                np.testing.assert_allclose(s,a['estimates'][k][col][metric],atol=1.e-12)
    print('48 contrasts and fixed gate ok',b['critical'],b['passed'])

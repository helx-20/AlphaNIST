"""Check lead ordering, stale votes, pooled denominators and failure decomposition."""
from pathlib import Path
from copy import deepcopy
import numpy as np
import json
from road_lead import run,item,separate,read,FIRST

root=Path(__file__).resolve().parent
d=run(root,100)
r=d['stages'][-1]
assert r['done']==2676828+412026+200005
assert np.array_equal(r['next_lead'],[[2491241,114778,0],[300769,0,90034],[0,50453,126349]])
assert d['all']['switches']==2393234
for old,new in [(0,0),(0,1),(3,1),(0,3)]:
    x,y=d['stages'][old],d['stages'][new]
    v=separate(x,y)
    w=separate(y,x)
    for k in v:
        np.testing.assert_allclose(v[k],-np.array(w[k]),atol=1.e-14)
    for r in (x,y):
        assert r['done']==r['obsolete']+r['clipped']+r['switches']+r['undesignated']
        assert abs(r['overall']-np.dot(r['failure_rate'],r['restart_frac']))<1.e-14
raw=json.loads((root/d['stages'][0]['input']).read_bytes())['ranks'][1]
for k,ix in [('assigned',(0,1)),('decisions',(1,0,1)),('by_lead',(1,2)),('starts',(3,0)),('per_group',(0,2,1))]:
    bad=deepcopy(raw)
    cell=bad['recovery'][k]
    for j in ix[:-1]:
        cell=cell[j]
    cell[ix[-1]]+=10**7
    try:
        item(bad)
    except AssertionError:
        continue
    raise AssertionError(k)
try:
    read(root,82,FIRST)
except AssertionError:
    pass
else:
    raise AssertionError('wrong parent')
print('Four windows, update matrix, symmetric decomposition and six counterexamples passed')

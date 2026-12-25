"""Slope time units, direct scale differences, and parentage across restarts."""
import json
from pathlib import Path
import numpy as np
from scale_path_report import check_series,CELLS,BASE_CELLS
from scale_path_stats import coefficients,family,paths

cells={**BASE_CELLS,**CELLS}
keys=list(cells)+list(cells.values())
rng=np.random.default_rng(132)
rng.shuffle(keys)
rules=coefficients(cells)
assert len(rules)==18
level={}
for name in cells:
    m=name[3]
    a=int(name[-2:])-72
    level[name]=(a*2 if m=='q' else a if m=='p' else 0)
    level[cells[name]]=level[name]*3+2
y=np.array([level[k] for k in keys],dtype=float)
r=family(y,np.broadcast_to(y,(5,len(y))),keys,cells)
assert r['estimable']==0 and all(x['joint'] is None for x in r['rows'].values())
for arm in ['split','batch']:
    for scale,factor in [('native',3.),('small',1.),('change',-2.)]:
        mean=4.5 if arm=='split' else 5.
        for metric,target in [('slope',1.),('mean',mean),('shift',4.)]:
            assert np.isclose(r['rows'][f'{arm}_{metric}_{scale}']['value'],target*factor)
x=rng.normal(size=(500,40))
r=family(y,x,keys,cells)
assert r['estimable']==18 and r['critical']>1.
z=[]
for group,pairs in paths().items():
    xi=np.arange(1,1+len(pairs))*(2 if group=='batch' else 1)
    M=np.column_stack([np.ones(len(pairs)),xi])
    estimates=[]
    for lookup in [cells,{k:k for k in cells}]:
        u=np.stack([x[:,keys.index(lookup[l])]-x[:,keys.index(lookup[b])] for l,b in pairs],1)
        first,later=np.split(u,2,axis=1)
        estimates.append([u.mean(1),np.linalg.lstsq(M,u.T,rcond=None)[0][1],later.mean(1)-first.mean(1)])
    for scale,draw in zip(['native','small','change'],[*estimates,np.subtract(*estimates[::-1])]):
        for metric,v in zip(['mean','slope','shift'],draw,strict=True):
            row=r['rows'][f'{group}_{metric}_{scale}']
            assert np.isclose(row['se'],v.std(ddof=1))
            z.append(np.abs(v-row['value'])/v.std(ddof=1))
assert np.isclose(r['critical'],np.quantile(np.max(z,0),.95))
try:
    coefficients({**cells,'z76q75':'n76quad76'})
    raise RuntimeError('accepted a duplicate')
except AssertionError:
    pass
if Path('doseResult76.json').is_file():
    from scale_path_report import report
    t={k:json.loads(report(k).read_bytes())['training'][k] for k in CELLS.values()}
    t.update(json.loads(Path('doseResult76.json').read_bytes())['training'])
    check_series(t,cells)
    for k,v in [('n76quad73','initial'),('n80price79','parent'),('s76plain74','receipt'),('n76price74','center')]:
        try:
            check_series({**t,k:{**t[k],v:'wrong'}},cells)
            raise RuntimeError('accepted invalid path')
        except AssertionError:
            pass
print('scale path tested')

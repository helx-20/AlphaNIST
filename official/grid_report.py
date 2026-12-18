"""Describe four play-mode arms; require identical start observations for pairing."""
import json
import sys
from pathlib import Path

runs = [json.loads(Path(x).read_text()) for x in sys.argv[1:]]
assert len(runs)==4 and [r['factor'] for r in runs]==[0,.9,0,.9]
assert runs[0]['sha']==runs[1]['sha']!=runs[2]['sha']==runs[3]['sha']
for key in ('initial','names','flags','seed'):
    assert len({str(r[key]) for r in runs})==1, key
common = sorted(set.intersection(*(set(r['lane']) for r in runs)))
assert common
maps = [dict(zip(r['lane'],zip(r['task'],r['outcome'],strict=True),strict=True)) for r in runs]
assert all(len({m[i][0] for m in maps})==1 for i in common)
print('matched',len(common),'labels',runs[0]['flags'])
for r,m in zip(runs,maps):
    y=[m[i][1] for i in common]
    counts=list(map(sum,zip(*y)))
    print(r['sha'][:10],r['factor'],'excluded',r['excluded'],'flags',counts,
          'multi',sum(sum(x)>1 for x in y),'success_without_safety',sum(x[3] and not any(x[:3]) for x in y))

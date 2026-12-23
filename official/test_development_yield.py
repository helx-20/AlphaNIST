from copy import deepcopy
from pathlib import Path
import json

from development_yield import ROOT,render,metrics
from yield_plot import marks
from test_seed_selection import reject


if __name__=='__main__':
    d=json.loads((ROOT/'yield53.json').read_bytes())
    assert render(d)==(ROOT/'YIELD_CN.md').read_text()
    points=marks(d)
    assert len(points)==sum(not r['archive'] for r in d['rows'])
    assert {r['method'] for r in points}=={r['name'] for r in d['rows'] if not r['archive']}
    assert [r['net'] for r in points]==sorted((r['net'] for r in points),reverse=True)
    assert (ROOT/'yield53.png').read_bytes().startswith(bytes.fromhex('89504e470d0a1a0a'))
    for row in d['rows']:
        v=json.loads((ROOT/row['file']).read_bytes())
        assert row['archive']==(row['wave']>=901)
        assert row['net']==v['totals'][row['name']]['success']-v['totals']['ordinary']['success']
        assert row['coefficients']['events']==row['total']['failed']
        assert row['model']==v['training'][row['name']]['sha'] and row['log']==v['training'][row['name']]['log']
    p=d['controls']['eight']
    from five_banks import BASE
    r=dict(p,coefficients=dict(any=p['coefficients']),solver_faults=0,entropy=0.,
           ranks=[dict(seed=i) for i in (66,67)],start=BASE,updates=1000,
           trace=[dict(actions=p['total']['steps'])],model=dict(sha=p['model']))
    assert metrics(r)==p
    for edit in (lambda x:x['total'].update(safety=0),
                 lambda x:x['coefficients']['any'].update(roots=0),
                 lambda x:x['coefficients']['any'].update(slot_ess=1),
                 lambda x:x['ranks'].reverse()):
        z=deepcopy(r)
        edit(z)
        reject(lambda:metrics(z))
    print('DEVELOPMENT_YIELD_OK')

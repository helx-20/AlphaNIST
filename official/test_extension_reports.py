"""Verify shift and joint effect reports on old tapes and in-memory test panels."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import cool_progress
from cool_suite import streams
from first_alignment import compare as compare_calls
from flat_progress import check_effects,OLD,KIND,OUTCOMES
from flat_suite import joint,assess
from long_panel import indicators
from refresh_endpoint import compare
from test_grow_progress import reject


def test_offsets():
    # Reuse real startup data, including the rank-zero offset, under test-only labels.
    root=Path(__file__).parent
    pilot=json.loads((root/'firstOpen65.json').read_bytes())
    doc=deepcopy(pilot)
    x=doc['inputs']
    x['40']=deepcopy(x['60'])
    x['1000']=deepcopy(x['60'])
    doc['pairs']['7000_1000']=json.loads(json.dumps(compare_calls(x['7000'],x['1000'])))
    a=dict(parent='p',entropy_on=1000,entropy_off=0,**x['7000'])
    b=dict(x['1000'],start='p',entropy=0,updates=1000)
    d=dict(training=dict(growplain59=a,reclose59=b),checks=dict(first_rollout=streams(a,b)))
    lookup={'firstOpen65.json':pilot,'firstAll65.json':doc}
    for n in ('60','40','1000'):
        lookup['SearchGrowplainS68U'+n+'.json']=x[n]
    with patch.object(cool_progress,'here',lambda _,name:lookup[name]):
        run=lambda:cool_progress.alignment(root,d)
        rows=run()
        assert [r['offsets'] for r in rows]==[[[-9,23]],[[0,32]]]
        rows[0]['offsets'][0][0]*=-1
        reject(run)
        rows[0]['offsets'][0][0]*=-1
        rows[1]['actions']=[]
        reject(run)


def test_effects():
    rng=np.random.default_rng(741)
    shape=(5,5,4096)
    slots=np.broadcast_to(np.arange(shape[-1])//32,shape)
    new=tuple(k+'65' for k in KIND)
    panel={m:(rng.integers(0,3,size=shape),rng.integers(1,376,size=shape)) for m in (*OLD,*new)}
    for y,t in panel.values():
        t[y==2]=375
    cols={m:indicators(*r) for m,r in panel.items()}
    fields=dict(by_task='clean',safety='safety',timeout='timeout')
    def totals(select):
        return {m:{k:select(v[f]).tolist() for k,f in fields.items()} for m,v in cols.items()}
    d=dict(totals=totals(lambda a:a.sum((0,2))),
           counts={m:{k:int(v.sum()) for k,v in r.items()} for m,r in cols.items()},
           records=[dict(models=totals(lambda a:a[i].sum(1))) for i in range(5)],effects={})
    early=dict(pairs={m[:-2]+'_minus_flatplain':compare(panel,slots,OLD[0],m,200) for m in OLD[1:]})
    for k in OUTCOMES:
        col={m:v[k] for m,v in cols.items()}
        e=d['effects'][k]=assess(col,slots,new,200)
        if k=='clean':
            d['simultaneous']=joint(col,slots,new,e,200)
    run=lambda:check_effects(d,early,new)
    run()
    for v in (d['effects']['clean']['change_plain']['by_bank'],d['effects']['timeout']['tree']['by_task'],
              d['simultaneous']['intervals']['plain'],early['pairs']['flowtree_minus_flatplain']['outcomes']['by100']['macro']['interval']):
        old=v[:]
        v[0]+=1
        v[1]-=1
        reject(run)
        v[:]=old
    run()


if __name__=='__main__':
    test_offsets()
    test_effects()
    print('EXTENSION_REPORTS_OK')

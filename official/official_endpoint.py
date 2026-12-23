"""Check the official continuation against its own parent, common start and same-age endpoints."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from adaptive_compare import run as adaptive
from development_pairs import estimate
from fixed_five import SEEDS,STAMP,TASKS,verify
from long_panel import indicators,read_lanes
from refresh_endpoint import compare,reconcile
from start_series import starting
from state_risk import digest


REFS=('base53','adaptive54','plain54','plain59','fixed59','fresh59')
FIELDS=('clean','safety','timeout','by100')


def reverse(r,opposite,slots=37530):
    """The four-arm table subtracts official. Here subtract each reference."""
    q=r['outcomes']['clean']
    assert r['slots']['total']==slots
    assert (q['won'],q['lost'])==(opposite['losses'],opposite['wins'])
    assert q['net']==-opposite['net']
    for k in ('by_task','by_bank'):
        assert q[k]==[-i for i in opposite[k]]
    for key in (*TASKS,'macro','other_four'):
        a,b=q[key],opposite[key]
        np.testing.assert_allclose(a['pp'],-b['pp'],rtol=0.,atol=1.e-12)
        np.testing.assert_allclose(a['interval'],-np.asarray(b['interval'])[::-1],rtol=0.,atol=1.e-12)


def analyze(panel,slots,reps=5000):
    assert set(panel)==set(REFS)|{'adaptive59'}
    measures={k:indicators(*p) for k,p in panel.items()}
    counts={k:{m:int(v.sum()) for m,v in a.items()} for k,a in measures.items()}
    assert all(p['clean']+p['safety']+p['timeout']==slots.size for p in counts.values())
    pairs={k:compare(panel,slots,k,'adaptive59',reps) for k in REFS}
    before=compare(panel,slots,'plain54','adaptive54',reps)
    control=compare(panel,slots,'plain54','plain59',reps)
    for name,row in {**pairs,'early':before,'ordinary':control}.items():
        ref=row['reference']
        arm=row['candidate']
        for m in FIELDS:
            assert row['outcomes'][m]['net']==counts[arm][m]-counts[ref][m]
    # Difference of paired differences on the same bootstrap draws.
    paths=dict(adaptive59=1,adaptive54=-1,plain59=-1,plain54=1)
    values={k+'_'+m:measures[k][m] for k in paths for m in FIELDS}
    differences=estimate(values,slots,{m:{k+'_'+m:a for k,a in paths.items()} for m in FIELDS},reps)
    for m,z in differences.items():
        for k in ('net','by_task','by_bank'):
            for a,b in [(pairs['adaptive54'],control),(pairs['plain59'],before)]:
                np.testing.assert_array_equal(z[k],np.subtract(a['outcomes'][m][k],b['outcomes'][m][k]))
    assert sum(differences[k]['net'] for k in FIELDS[:3])==0
    return dict(counts=counts,official_minus=pairs,ordinary_change=control,
                official_minus_ordinary54=before,change_in_gap=differences)


def run(root):
    early,slots,files=starting(root,with_split=False)
    p=Path('adaptiveFive59000.json')
    v=json.loads(p.read_bytes())
    verify(v)
    assert v['reference']=='adaptive59' and v==adaptive(root,59000)
    late,ids=read_lanes(root,[v])
    assert np.array_equal(slots,ids)
    assert list(late)==['plain59','fixed59','fresh59','adaptive59']
    data=analyze({**early,**late},slots)
    before=json.loads(Path('officialFive.json').read_bytes())
    reconcile(data['official_minus_ordinary54'],before['contrasts']['official'])
    for k,row in v['contrasts'].items():
        reverse(data['official_minus'][k],row)
    q=Path('endpointOrigin54.json')
    past=json.loads(q.read_bytes())
    assert past['initial']==files and past['manifest']==STAMP
    assert past['endpoint']==digest(Path('refreshEndpoint54.json'))
    for k,c in past['counts'].items():
        assert data['counts'][k]==c
    for name,c in past['changes'].items():
        for metric in FIELDS:
            base=data['official_minus']['base53']['outcomes'][metric]
            rel=data['official_minus'][name]['outcomes'][metric]
            for key in ('net','by_task','by_bank'):
                np.testing.assert_array_equal(c['outcomes'][metric][key],np.subtract(base[key],rel[key]))
    return dict(manifest=STAMP,banks=list(SEEDS),tasks=list(TASKS),trials=slots.size,
                initial=files,origin=digest(q),endpoint=digest(p),classes=['clean','safety','timeout'],**data)


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

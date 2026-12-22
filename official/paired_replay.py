"""Independently reassemble paired development comparisons on the receiving host."""
from pathlib import Path
import json
import sys

import numpy as np

from five import TASKS
from five_report import summarize
from paired_development import (BANKS, CANDIDATES, REF, SEEDS, labels, reference,
                                uncertainty, validate)
from paired_jobs import resolve, validate_host, verify_banks
from parallel_report import (check_stage, compact, evaluation_log, exact, provenance)
from search_outcomes import LABELS, pair, read
from search_trial import Trial
from state_risk import digest


def verify_stage(review, report, base, cfg):
    host=report['host']
    assert host['plan']==digest(review/'plan.json')
    assert cfg==json.loads((review/'plan.json').read_bytes())
    validate_host(report,cfg)
    validate(report,base,cfg['order'])
    for key,(m,s) in labels(cfg['order']).items():
        t=Trial(m,s,1000)
        owner=review.parent
        row=json.loads((owner/(t.stem+'.json')).read_bytes())
        assert row['name']==m and row['stem']==t.stem
        assert compact(row)==report['training'][key]
        v=host['training'][key]
        path=owner/(t.stem+'.log')
        assert digest(path)==row['log']
        provenance(path.read_text().splitlines(),t,gpu=v['gpu'],base=cfg['code'])
        stage=owner/('stage-'+t.stem+'.json')
        assert digest(stage)==v['stage']
        check_stage(json.loads(stage.read_bytes()),base['training']['c'+key[1]],row)
    for i,s in enumerate(BANKS):
        folder=review/str(s)
        ev=report['evaluations'][i]
        for k in CANDIDATES:
            name=f"dev{cfg['wave']}-{s}-{k}"
            path=review/(name+'.log')
            v=host['tests'][i][k]
            assert digest(path)==v['log']
            lines=path.read_text().splitlines()
            exact(lines,'DEV_PLAN',f"DEV_PLAN {name} {host['plan']}")
            r=ev['models'][k]
            g=base['host']['tests'][i]['c'+k[1]]['gpu']
            assert g==v['gpu']
            summary=folder/(k+'-summary.json')
            assert digest(summary)==v['summary']
            evaluation_log(lines,k,name,r['sha'],ev['bank'],r['record'],
                           v['summary'],gpu=g,base=cfg['code'],prefix='')
            assert summarize(json.loads((folder/(k+'.json')).read_bytes()))==json.loads(summary.read_bytes())


def compute(values,data):
    """Use aligned outcomes and slots from all four tables, including each start model."""
    order=data['order']
    keys=REF+CANDIDATES
    assert set(values)==set(keys)
    slots=np.stack([t[2] for t in values['start']])
    assert slots.shape==(4,5,4096)
    ys={}
    full={}
    for k in keys:
        x,n,s=(np.stack(z) for z in zip(*values[k],strict=True))
        assert x.shape==n.shape==s.shape==slots.shape and np.array_equal(s,slots)
        assert np.isin(x,[0,1,2,3]).all()
        ys[k]=(x==0).astype(np.int8)
        full[k]=tuple(np.concatenate(z,axis=1) for z in (x,n,s))
    gaps,switches=uncertainty(ys,slots,order)
    assert gaps==data['contrasts'] and switches==data['switches']
    result={}
    for p,m in zip('ab',order,strict=True):
        c=data['counts'][m]
        sides={}
        for j in range(2):
            key=str(j+1)
            delta=pair(full['c'+key],full[p+key])
            for label in ('won','lost'):
                assert delta['all'][label]==sum(switches[m][label][j])
            assert delta['all']['net']==c['pairs'][j]
            sides[key]=delta
        for i,t in enumerate(TASKS):
            assert sum(v['tasks'][t]['net'] for v in sides.values())==c['tasks'][i]
        result[m]=sides
    return result


def run(path):
    data=json.loads(path.read_bytes())
    cfg=resolve(data['wave'])
    base=reference(Path(__file__).with_name('confirmVariants52.json'))
    root=path.parent
    verify_banks(root,base)
    verify_stage(root,data,base,cfg)
    values={k:[read(root/str(r['seed']),k,r,k) for r in data['evaluations']]
            for k in REF+CANDIDATES}
    return dict(source=digest(path),wave=data['wave'],training_seeds=list(SEEDS),
                trials_per_model=81920,labels=list(LABELS),rows='ordinary',
                columns='candidate',pairs=compute(values,data))


if __name__=='__main__':
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))

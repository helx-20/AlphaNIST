"""Verify engineering runs on the original host before paired development."""
import json
from pathlib import Path
import sys

from light_split import schedule
from paired_jobs import fingerprint, resolve
from parallel_report import signature, compact
from protected_pool import PROTECTED, RETAINED
from reset_strata import STRATA
from slot_prior import LONG_PRIORS
from search_training import run
from search_trial import Trial, ONLINE
from state_risk import digest
from temporal_rank import TIMED

CHECKS = {
    36:('ordinary','afd552a4645536da376a9302a5e05af4bd01903b810e4bb6d86d56c8aa7fe628'),
    128:('history','50d8049054a257b0ce4ce0a231ef2a9bcc4dee36e382d82da0c7122c142c6c65'),
}


def pilot(t,record,ref):
    assert record['stem']==t.stem and t.first==966 and record['name']==t.name
    assert signature(record)==signature(ref)
    assert [x['seed'] for x in signature(record)]==[966,967]
    assert all(record[k]==ref[k] for k in ('start','initial_lr','updates','solver_faults','entropy'))
    assert ref['total']['steps']==record['total']['steps']==262144*t.updates
    assert record['model']['sha']!=ref['model']['sha']
    result=compact(record)
    if t.name in (*STRATA,*LONG_PRIORS):
        assert t.updates==128 and t.name in ONLINE and result['prefix_copies']==0
        assert record['proposal_mix']==(0. if t.name=='strata' else .5)
        for rank in record['ranks']:
            h=rank['history']
            assert [v['first'] for v in h]==[0,1950,3550]
            assert h[0]['min_ratio']==h[0]['max_ratio']==1.
            for v in h[1:]:
                if t.name=='strata':
                    assert v['min_ratio']==v['max_ratio']==1.
                else:
                    assert 0<v['min_ratio']<1<v['max_ratio']<=2.
        if t.name in LONG_PRIORS:
            group,variance,strength=LONG_PRIORS[t.name]
            assert record['half_life_updates']==900 and record['cost_exponent']==.5
            assert (record['cell_prior'],record['variance_factor'],record['slot_prior'])==(group,variance,strength)
            result.update(proposal_mix=.5,cell_prior=group,variance_factor=variance,
                          slot_prior=strength,half_life_updates=900)
        else:
            result.update(proposal_mix=record['proposal_mix'],order=record['order'])
    else:
        assert t.updates==36 and t.name not in ONLINE and result['prefix_copies']>0
        assert (record['period'],record['quota'])==schedule(t.name)
        for rank in record['ranks']:
            forks=rank['forks']
            assert ('retained' in forks)==(t.name in RETAINED)
            assert ('protection' in forks)==(t.name in PROTECTED)
            assert ('temporal' in forks)==(t.name in TIMED)
            assert sum(z['copies'] for z in forks['by_task'])==forks['copies']
            if 'retained' in forks:
                assert forks['retained']['draws']==forks['cuts']
            if 'protection' in forks:
                assert [x['drawn']['n'] for x in forks['protection']['by_task']]==[
                    b['copies'] for b in forks['by_task']]
            if 'temporal' in forks:
                assert forks['temporal']['low']['frames']==4*forks['copies']
        result.update(period=record['period'],quota=record['quota'],
                      forks=[r['forks'] for r in record['ranks']])
    return result


def verify(root,w):
    plan=resolve(w)
    steps=128 if w in (16,17) else 36
    name,sha=CHECKS[steps]
    ref=Trial(name,966,steps)
    p=Path(ref.stem+'.json')
    assert digest(p)==sha
    base=json.loads(p.read_text())
    assert digest(Path(ref.stem+'.log'))==base['log']
    table={name:compact(base)}
    for m in plan['order']:
        t=Trial(m,966,steps)
        row=json.loads(Path(t.stem+'.json').read_text())
        assert row==json.loads(json.dumps(run(root/'target20',t),allow_nan=False))
        table[m]=pilot(t,row,base)
    return dict(wave=w,engineering_only=True,plan=fingerprint(plan),reference=sha,training=table)


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

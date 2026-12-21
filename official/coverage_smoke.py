"""Compare reduction paths on matched 36-update safety-only integration runs."""
from ast import literal_eval
from pathlib import Path
import json
import sys
from coverage_report import check
from matched import sha
from target_report import exposure,check_tree


def run(root,arms=('draw','loss')):
    assert tuple(arms) in (('draw',),('draw','loss'))
    first=root/'checkA'
    model=sha(root.parent/'rollouts/StableCause20.pt')
    result={}
    for arm in arms:
        loss=arm=='loss'
        work=root/('checkC' if loss else 'checkB')
        log=Path('smokeTargetLossStableC.log' if loss else 'smokeTargetTreeStableB.log')
        lines=log.read_text().splitlines()
        assert any(s.startswith('VERIFIED ') and '/model_53036.pt 1152 ' in s for s in lines)
        for seed in (966,967):
            for kind in ('catalog','control'):
                assert sha(work/f'{kind}-{seed}.pt')==sha(first/f'{kind}-{seed}.pt')
            assert lines.count(f'CAUSE_START {seed} {model} safety')==1
            assert lines.count(f'PPO_REDUCTION {seed} {arm} rollout')==1
        end,=[s for s in lines if s.startswith('TRAIN_END 1152 ')]
        fault,total,_,_,changed=literal_eval(end.split(' ',2)[2])
        assert fault==changed==0
        ledger=exposure(work,'tree',None,1152,(966,967))
        assert ledger['draw']['total']==total+8192
        forest=check_tree(log,work/'tree-36',1152)['counts']
        assert forest['repeat_events']>0 and min(forest['actual_fan'].values())>0
        ledger['failure_weights']=forest['failure_weights']
        assert forest['distinct_failed_slots']==ledger['all']['failed_slots']
        coverage=check(work,'tree',(966,967),1152,loss,ledger)
        assert coverage['steps']==9437184
        assert ledger['all']['failed']==coverage['any']['raw']
        assert ledger['all']['safety']==coverage['safety']['raw']
        result[arm]=dict(completed=total,faults=fault,coverage=coverage,forest=forest)
    return dict(classifier=model,updates=36,seeds=[966,967],arms=result)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2:] or ('draw','loss')),indent=2,allow_nan=False))

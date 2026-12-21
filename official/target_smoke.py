"""Reconcile the three small validation launches before interpreting long training runs."""
from ast import literal_eval
from pathlib import Path
import json
import sys
from target_report import MODES,exposure,check_tree


def run(root):
    report={}
    for mode in MODES:
        log=Path('smokeTarget'+mode.title()+'StableA.log')
        lines=log.read_text().splitlines()
        assert any(s.startswith('VERIFIED ') and '/model_53036.pt 1152 ' in s for s in lines)
        assert sum(s.startswith('TARGET_START ') and s.endswith(' age_zero') for s in lines)==2
        row,=[s for s in lines if s.startswith('TRAIN_END 1152 ')]
        fault,total,_,_,changed=literal_eval(row.split(' ',2)[2])
        assert fault==changed==0
        ledger=exposure(root,mode,None,1152,(966,967))
        assert ledger['draw']['total']==total+8192
        stats=ledger['all']
        summary=dict(steps=9437184,completed=total,failures=stats['failed'],
                     safety=stats['safety'],timeouts=stats['failed']-stats['safety'],
                     distinct_failed_slots=stats['failed_slots'],failed_roots=stats['failed'],
                     solver_faults=fault)
        assert summary['failures']==sum(x['failed'] for x in ledger['by_task'])
        r=dict(summary=summary,exposure=ledger)
        if mode=='tree':
            t=check_tree(log,root/'tree-36',1152)['counts']
            assert t['repeat_events']>0 and min(t['actual_fan'].values())>0
            assert t['distinct_failed_slots']==summary['distinct_failed_slots']
            summary['failed_roots']-=t['extra_failures_on_same_root']
            r['branching']=t
        report[mode]=r
    return dict(seed=[966,967],updates=36,arms=report)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

"""The history plan was locked before an extra wave began collecting tables."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import search_confirm as s
import slate_confirm as ledger


def reject(fn):
    try:
        fn()
    except (KeyError,AssertionError,FileNotFoundError):
        return
    raise AssertionError('missing evidence accepted')


def test():
    plan=dict(wave=2,method='history',prior_score=dict(lock='3',tables=list(range(56,64))))
    before=deepcopy(plan)
    prior=[dict(wave=i,lock=str(i)) for i in (3,4)]
    row=dict(reference_tables=list(range(72)),previous=[dict(x,tables=list(range(a,a+8)))
             for a,x in zip((56,64),prior)],independent_tables=4)
    lock=dict(ledger.ADMITTED)[2]
    root=Path('.')
    run=lambda:s.run(root,lock,2)
    with patch.object(s,'locked',return_value=(root,plan,{})), \
         patch.object(s,'digest',side_effect=str), \
         patch.object(ledger,'history',return_value=(list(range(56)),prior)), \
         patch.object(ledger,'disjoint',return_value=row) as check, \
         patch.object(s,'trained') as trained:
        assert s.history_check(root,lock,plan,{})==row
        derived=check.call_args.args[1]
        assert derived['reference_tables']==list(map(str,range(56)))
        assert derived['prior']==prior and plan==before
        row['independent_tables']=0
        assert s.history_check(root,lock,plan,{},evaluation=False)==row
        reject(run)
        row['independent_tables']=4
        row['previous'][0]['tables'][0]=-1
        reject(run)
        row['previous'][0]['tables'][0]=56
        row['reference_tables'].pop()
        reject(run)
        prior.pop()
        reject(run)
        trained.assert_not_called()
        assert plan==before


if __name__=='__main__':
    test()
    print('HISTORY_CHECK_OK')

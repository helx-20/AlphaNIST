"""Check the predeclared reset, inspection and fresh-copy criteria for this trial."""
import hashlib
import json
from pathlib import Path
import sys


def decide(reset,high,failures,eligible,hits,uniform,copied):
    assert 0<=high<=reset and reset>0 and 0<=hits<=eligible<=failures and failures>0
    assert uniform>0 and copied>=0
    decisions=dict(reset=5*high>reset,clock=2*eligible>=failures,
                   ranking=eligible>0 and 5*hits>=eligible,copies=copied>=2*uniform)
    return dict(accepted=all(decisions.values()),tests=decisions,
                reset_recall=high/reset,clock_coverage=eligible/failures,
                conditional_recall=hits/eligible if eligible else None,
                unconditional_recall=hits/failures,continuation_ratio=copied/uniform)


def qualify(directory,model):
    def read(name):
        return json.loads((directory/(name+'53.json')).read_text())
    a=read('resetProjection')
    b=read('rank')
    g=read('branchGate')
    sha=hashlib.sha256(model.read_bytes()).hexdigest()
    assert a['rank_sha']==b['stream'] and a['score_sha']==b['config']['score_sha']
    assert sha==a['score_sha']['equal']==g['config']['score_sha']['equal']
    assert b['config']['sha']==g['config']['sha']
    assert b['config']['reference_panel']==g['config']['reference_panel']
    assert g['config']['draw_seed']!=b['config']['draw_seed']
    assert g['config']['period']==8 and b['config']['factor']==g['config']['factor']==0.
    assert b['config']['horizon']==g['config']['horizon']==350
    # Use only the original start cohort in the gate. The repeat is a sensitivity check.
    start=a['arms']['calibration53']
    main=b['arms']['equal']['8']
    control=g['arms']['uniform']
    equal=g['arms']['equal']
    assert start['starts']==b['starts']==40960
    assert control['continuations']==equal['continuations']==19200
    d=decide(start['observed']['safety'],start['models']['equal']['high']['safety']['hits'],
             b['safety'],main['eligible_safety'],main['hit_safety'],
             control['safety']['count'],equal['safety']['count'])
    assert d['tests']['copies']==g['contrasts']['safety']['equal']['ratio_at_least_two']
    for key,combo in (('calibration53','comboCalibration'),('calibrationRepeat53','comboRepeat')):
        cal=read(combo)
        assert cal['hashes']['control']==a['arms'][key]['control_sha']
        assert cal['hashes']['ranks']==b['stream'] and cal['score']==sha
        assert cal['mix']==1/9 and cal['period']==8 and cal['combo']['overall']['starts']==40960
    return dict(score=sha,policy=b['config']['sha'],**d)


if __name__=='__main__':
    result=qualify(Path(sys.argv[1]),Path(sys.argv[2]))
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result['accepted']:
        raise SystemExit(1)

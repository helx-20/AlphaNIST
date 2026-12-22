"""Exercise ties, missing arms, a mismatched reference and all-negative results."""
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
from variant_study import nominate,SLATE,BASELINE,check_baseline,comparisons
from state_risk import digest


def reject(fn):
    try:
        fn()
    except (AssertionError,KeyError):
        return
    raise AssertionError('invalid slate accepted')


def test():
    counts={k:20254 for k in ('ordinary',*SLATE)}
    assert nominate(counts)[1] is None
    for k in reversed(SLATE):
        counts[k]+=1
        assert nominate(counts)[1]==k
    counts['ordinary']+=2
    assert nominate(counts)[1] is None
    reject(lambda:nominate({k:n for k,n in counts.items() if k!='rms'}))
    reject(lambda:nominate(dict(counts,mean=20480)))
    counts['thin']+=25
    assert nominate(counts)[1]=='thin'
    y={k:(np.arange(20480)<v).reshape(5,-1).astype(np.int8) for k,v in counts.items()}
    y.update(start=y['ordinary'])
    d=comparisons(y,np.arange(20480).reshape(5,-1)%128,methods=('ordinary',*SLATE))
    assert d['thin_minus_ordinary']['net']==24 and d['mass_minus_ordinary']['net']==-1
    here=Path(__file__).parent
    file=here/'parallelStudy.json'
    assert digest(file)==BASELINE
    data=json.loads(file.read_text())
    source=data['training']['ordinary']
    base={**source,'start':data['start'],'name':'ordinary',
          'trace':[dict(actions=source['total']['steps'],sha=source['model']['sha'],
                        prefix_events=0,prefix_copies=0)],
          'coefficients':{'any':{'root_ess':source['failure_root_ess']}}}
    records={k:{a:b for a,b in data['evaluation']['models'][k].items() if a not in ('gpu','log')}
             for k in ('start','ordinary')}
    check_baseline(data,base,records)
    bad=deepcopy(records)
    bad['ordinary']['record']=records['start']['record']
    reject(lambda:check_baseline(data,base,bad))
    reject(lambda:check_baseline(data,dict(base,log='altered'),records))
    print('VARIANT_STUDY_OK')


if __name__=='__main__':
    test()

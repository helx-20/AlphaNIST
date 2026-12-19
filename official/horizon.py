"""Separate extra-time successes from any change in the 350-step prefix."""
import json
from pathlib import Path
import sys
from collections import Counter
from five_report import summarize, TASKS
from paired_five import reason


def report(a,b):
    assert a['bank']==b['bank'] and a['info']==b['info']
    assert a.get('horizon_steps',350)==350 and b['horizon_steps']==375
    short,long = summarize(a),summarize(b)
    counts = {task:Counter() for task in TASKS}
    identical = 0
    for x,y in zip(a['trials'],b['trials'],strict=True):
        for k in ('seed','factor','sha','slots','task','lane','tag','flags'):
            assert x[k]==y[k],k
        identical += int(x['initial']==y['initial'])
        for task,t,u,r,s in zip(y['task'],x['length'],y['length'],x['outcome'],y['outcome'],strict=True):
            c = counts[y['names'][task]]
            c['n'] += 1
            c['old14'] += int(reason(r)=='success')
            c['prefix14'] += int(u<=350 and reason(s)=='success')
            c['extra'] += int(u>350 and reason(s)=='success')
            c['total15'] += int(reason(s)=='success')
            c['early_changed'] += int((t<350 or u<350) and (t!=u or r!=s))
            # Censor the longer run at tick 350, ignoring the timeout bit alone.
            prefix = reason(s) if u<=350 else 'timeout'
            c['boundary_changed'] += int(t==350 and u>=350 and reason(r)!=prefix)
            c['prefix_outcome_changed'] += int(reason(r)!=prefix)
            c['prefix_success_changed'] += int((reason(r)=='success') != (prefix=='success'))
            c['extended'] += int(u>350)
    for task,c in counts.items():
        assert c['prefix14']+c['extra']==c['total15']==long['tasks'][task]['success']
        assert c['old14']==short['tasks'][task]['success']
    return dict(bank=b['bank'],model_sha=y['sha'],cap=y['factor'],matched_initial_batches=identical,
                batches=len(b['trials']),counts=counts,summary15=long)


if __name__=='__main__':
    print(json.dumps(report(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),indent=2))

"""Report independent per-task denominators and equal-task macro success."""
from collections import Counter
from statistics import mean
import json
from pathlib import Path
import sys
from five import TASKS


def summarize(data):
    assert data['info']['tasks']==list(TASKS) and len(data['info']['tags'])==7
    horizon = data.get('horizon_steps',350)
    assert horizon in (350,375)
    trials = data['trials']
    assert len({(r['sha'],r['factor']) for r in trials})==1
    assert len({r['seed'] for r in trials})==len(trials)
    groups = [Counter() for _ in range(7)]
    counts = {k:Counter() for k in TASKS}
    total = data.get('quick_per_task',32768)
    assert total == 32768 or (total == 4096 and len(trials) == 8)
    assert total % len(trials)==0
    width = total//len(trials)
    for r in trials:
        assert r['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
        assert len(set(r['lane']))==len(r['lane'])==width*5-r['excluded']
        for lane,idx,tag,t,y in zip(r['lane'],r['task'],r['tag'],r['length'],r['outcome'],strict=True):
            assert 0<=lane<width*5 and 0<=tag<7 and 1<=t<=horizon and len(y)==5 and any(y)
            name = TASKS[lane//width]
            assert r['names'][idx]==name
            for c in ([counts[name], groups[tag]] if name == 'rj45' else [counts[name]]):
                c['valid']+=1
                c['success']+=int(y[3] and not any(y[:3]))
                c['timeout_only']+=int(y[4] and not any(y[:4]))
                for key,i in [('speed',0),('contact',1),('bounds',2),('timeout',4)]:
                    c[key]+=y[i]
    assert sum(groups,Counter()) == +counts['rj45']
    by_start = [dict(tag=i, name=name, valid=c['valid'], success=c['success'],
                     timeout_only=c['timeout_only'],
                     rate=c['success']/c['valid'] if c['valid'] else None)
                for i,(name,c) in enumerate(zip(data['info']['tags'],groups,strict=True))]
    for c in counts.values():
        c['excluded']=total-c['valid']
        c['rate']=c['success']/c['valid']
    return dict(tasks=counts,rj45_by_start=by_start,macro=mean(c['rate'] for c in counts.values()))


if __name__=='__main__':
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text())),indent=2))

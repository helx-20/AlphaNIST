"""Single checkpoint readiness check, not a comparison."""
import json
import statistics
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text())
trials = data['trials']
assert len(trials) == len({t['seed'] for t in trials}) == 5
assert len({t['sha'] for t in trials}) == len({t['factor'] for t in trials}) == 1
scores = []
for r in trials:
    assert r['flags'] == ['abnormal','assembly_contact_force','oob','success','time_out']
    n = len(r['lane'])
    assert n + r['excluded'] == 640
    assert len(set(r['lane']))==n==len(r['slots'])==len(r['length'])==len(r['outcome'])==len(r['task'])
    assert all(1<=t<=375 for t in r['length'])
    by_task = [[] for _ in range(20)]
    for lane,task,y in zip(r['lane'],r['task'],r['outcome']):
        assert 0<=lane<640 and lane//32 == task and len(y)==5 and any(y)
        by_task[task].append(int(y[3] and not any(y[:3])))
    assert all(by_task)
    scores.append(statistics.mean(statistics.mean(v) for v in by_task))
    print(r['seed'], 'valid', n, 'excluded', r['excluded'], 'macro', scores[-1])
print('mean',statistics.mean(scores),'sample_sd',statistics.stdev(scores),'bank',data['bank'])

# The remaining summaries pool valid episodes across seeds and tasks.
def describe(rows):
    n = len(rows)
    return dict(n=n, success=sum(y for y,_,_ in rows),
                success_by_step2=sum(y and t<=2 for y,t,_ in rows),
                initially_aligned=sum(a for _,_,a in rows),
                success_unaligned=sum(y and not a for y,_,a in rows),
                n_unaligned=sum(not a for _,_,a in rows))

if all('start_xy_z_tilt' in r for r in trials):
    grouped = {tag:[] for tag in data['info']['tags']}
    for r in trials:
        for j,(xy,z,tilt),length,y in zip(r['tag'],r['start_xy_z_tilt'],r['length'],r['outcome'],strict=True):
            aligned = xy < .0025 and z < .001 and tilt < .025
            success = bool(y[3] and not any(y[:3]))
            grouped[data['info']['tags'][j]].append((success,length,aligned))
    for tag,rows in grouped.items():
        print(tag,describe(rows))
    print('pooled',describe(sum(grouped.values(),[])))

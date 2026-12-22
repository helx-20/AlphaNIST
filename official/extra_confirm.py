"""Run one more independent pair-of-pairs for the first passing method."""
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np

from five import TASKS
from same_bank import LOCKS
import slate_confirm as slate
from search_scoring import audit, confirmation, decide
from search_trial import START
from state_risk import digest

REPEAT = 30
PREVIOUS = {1:'confirm45', 3:'confirmScore49', 4:'confirmVariants52', 2:'confirmHistory45'}
ORDER = tuple(PREVIOUS)
LABELS = ('start','c1','c2','m1','m2')


def result_line(data, wave, stamp):
    """Check the decision against each pair's successes on the four banks."""
    p = data['plan']
    assert wave != REPEAT and data['lock'] == stamp and data['tasks'] == list(TASKS)
    assert p['wave'] == wave and p['updates'] == 1000 and p['entropy'] == 0
    assert p['start'] == START and p['control'] == 'ordinary'
    assert p['first_seeds'] == [66+4*wave,68+4*wave]
    assert p['evaluation_seeds'] == [2450000+1000*wave+j*100 for j in range(4)]
    blocks = data['evaluations']
    assert [r['seed'] for r in blocks] == p['evaluation_seeds']
    assert len({r['bank'] for r in blocks}) == 4
    t = data['result']
    assert t['trials_per_model'] == 81920
    assert set(t['models']) == set(LABELS)
    totals = {}
    for label in LABELS:
        m = t['models'][label]
        counts = [0]*5
        for r in blocks:
            assert set(r['models']) == set(LABELS)
            a = r['models'][label]
            assert len(a['by_task']) == 5 and a['success'] == sum(a['by_task'])
            assert all(type(n) is int and 0 <= n <= 4096 for n in a['by_task'])
            counts = [x+y for x,y in zip(counts,a['by_task'],strict=True)]
            expected = START if label == 'start' else data['training'][label]['model']['sha']
            assert a['sha'] == expected
        assert m['by_task'] == counts and m['success'] == sum(counts)
        totals[label] = sum(counts)
    net = [totals['m'+i]-totals['c'+i] for i in ('1','2')]
    stat = t['contrasts']['pooled']['macro']
    assert net == t['net_success'] and abs(stat['pp']-100*sum(net)/163840) < 1e-10
    assert all(np.isfinite(x) for x in stat['interval'])
    passed = decide(net,stat['interval'])
    assert passed is t['passed']
    return dict(wave=wave,lock=stamp,method=p['method'],net=net,
                interval=stat['interval'],passed=passed)


def winner(records, admissions):
    ids = [i for i,_ in admissions]
    assert len(ids) >= 5 and tuple(ids[:4]) == ORDER and REPEAT not in ids
    assert len(set(ids)) == len(ids) and all(5 <= w < REPEAT for w in ids[4:])
    assert [x['wave'] for x in records] == ids
    assert [x['lock'] for x in records] == [h for _,h in admissions]
    for x in records:
        assert all(type(n) is int and abs(n) <= 81920 for n in x['net'])
        assert all(np.isfinite(g) and abs(g) <= 100 for g in x['interval'])
        assert x['passed'] is decide(x['net'],x['interval'])
    assert [x['passed'] for x in records] == [False]*(len(records)-1)+[True]
    return records[-1]


def summary(root, file, wave, stamp):
    assert re.fullmatch(r'confirm[A-Za-z0-9]+\.json',file.name)
    payload = file.read_bytes()
    sha = hashlib.sha256(payload).hexdigest()
    if wave in PREVIOUS:
        assert sha == LOCKS[PREVIOUS[wave]]
    data = json.loads(payload)
    assert data['plan'] == json.loads((slate.folder_for(root,wave)/'choice.json').read_text())
    return data,dict(result_line(data,wave,stamp),sha=sha,file=file.name)


def lineage(root, paths):
    """Supply completed reports in order, starting with the fifth confirmation."""
    admissions = [(1,dict(slate.ADMITTED)[1])]
    admissions += [(q['wave'],q['lock']) for q in slate.predecessors(root,REPEAT)]
    files = []
    for w,name in PREVIOUS.items():
        fp = Path(name+'.json')
        if not fp.exists():
            fp = Path(__file__).resolve().parent/fp
        assert digest(fp) == LOCKS[name]
        files.append(fp)
    files.extend(paths)
    rows = []
    for (w,stamp),file in zip(admissions,files,strict=True):
        data,row = summary(root,file,w,stamp)
        rows.append(row)
        if w not in PREVIOUS:
            replay = slate.run(root,stamp,w)
            assert data == json.loads(json.dumps(replay,allow_nan=False))
    return rows, winner(rows,admissions)


def plan(root, primary, records):
    original = primary['plan']
    last = records[-1]
    assert original['wave'] == last['wave'] and original['method'] == last['method']
    assert primary['lock'] == last['lock'] and last['passed']
    refs,prior = slate.history(root,REPEAT)
    assert [d['wave'] for d in prior] == [r['wave'] for r in records[1:]]
    source = {(a['gpu'],a['code']) for a in primary['host']['training'].values()}
    assert {g for g,_ in source} == {0,2,4,6} and len({code for _,code in source}) == 1
    return dict(original,wave=REPEAT,first_seeds=slate.seed_pair(REPEAT),
                evaluation_seeds=slate.tables(REPEAT),screen=last['sha'],
                prior=prior,reference_tables=[digest(path) for path in refs],
                repeat_of=original['wave'],primary_lock=last['lock'],completed=records,
                training_code=next(iter(source))[1])


def freeze(root, paths):
    rows,last = lineage(root,paths)
    payload = paths[-1].read_bytes()
    assert hashlib.sha256(payload).hexdigest() == last['sha']
    primary = json.loads(payload)
    p = plan(root,primary,rows)
    for trial in slate.trial_map(p).values():
        assert not trial.folder(root/'target20').exists()
        assert not Path(trial.stem+'.log').exists()
    folder = slate.folder_for(root,REPEAT)
    folder.mkdir(mode=0o700,exist_ok=False)
    with (folder/'screen.json').open('xb') as f:
        f.write(payload)
    with (folder/'choice.json').open('x') as f:
        json.dump(p,f,indent=2,allow_nan=False)
    stamp = digest(folder/'choice.json')
    assert candidate(root,stamp,REPEAT)[1] == p
    print('EXTRA_LOCKED',p['method'],p['repeat_of'],stamp)


def locked(root, stamp, wave):
    """Only a previously registered digest may start a job or score a test."""
    assert wave == REPEAT and stamp and dict(slate.ADMITTED).get(wave) == stamp
    return candidate(root,stamp,wave)


def source_reference(w):
    if hasattr(slate, 'reference'):
        return slate.reference(w)
    # The execution host uses the exact primary protocol in force at launch.
    assert w in (5, 6, 7)
    ref = Path('parallelStudy.json')
    assert digest(ref) == slate.BASELINE
    return json.loads(ref.read_text())


def verify_primary(root, last, pending):
    """Include only the explicitly named pending directory in the prior check."""
    w, stamp = last['wave'], last['lock']
    if REPEAT in dict(slate.ADMITTED):
        assert dict(slate.ADMITTED)[REPEAT] == pending
        return slate.locked(root, stamp, w)[1]
    # Before the first write, lineage replays every primary. After the write
    # a nested slate.locked(w) would see the new directory as an unknown job.
    # Rebuild that same primary against a local candidate list. This grants
    # no training or scoring access and never alters the global admissions.
    proposed = (*slate.ADMITTED, (REPEAT, pending))
    prior = slate.predecessors(root, w, proposed)
    assert proposed[-2] == (w, stamp)
    folder = slate.folder_for(root, w)
    f, screen = folder/'choice.json', folder/'screen.json'
    assert digest(f) == stamp
    p = json.loads(f.read_text())
    assert p['wave'] == w and p['screen'] == digest(screen) and p['prior'] == prior
    q = slate.choose(json.loads(screen.read_text()), source_reference(w), w)
    assert q is not None
    q.update(prior=prior,reference_tables=p['reference_tables'],screen=p['screen'])
    assert p == q
    slate.trial_map(p)
    return p


def candidate(root, stamp, wave):
    """Verify a proposed choice before registering its digest."""
    assert wave == REPEAT
    folder = slate.folder_for(root,wave)
    file = folder/'choice.json'
    assert digest(file) == stamp and dict(slate.ADMITTED).get(wave,stamp) == stamp
    q = json.loads(file.read_text())
    primary = json.loads((folder/'screen.json').read_text())
    assert digest(folder/'screen.json') == q['screen']
    prior = [(1,dict(slate.ADMITTED)[1])]
    prior += [(t['wave'],t['lock']) for t in slate.predecessors(root,wave)]
    last = winner(q['completed'],prior)
    for r in q['completed']:
        assert re.fullmatch(r'confirm[A-Za-z0-9]+\.json',r['file'])
        path = Path(r['file'])
        if not path.exists():
            path = Path(__file__).resolve().parent/path
        _,expected = summary(root,path,r['wave'],r['lock'])
        assert r == expected
    assert last == dict(result_line(primary,last['wave'],last['lock']),
                        file=last['file'],sha=q['screen'])
    original = verify_primary(root,last,stamp)
    assert original == primary['plan']
    assert q == plan(root,primary,q['completed'])
    return folder,q,slate.trial_map(q)


def run(root, stamp, wave):
    folder,p,trials = locked(root,stamp,wave)
    models,details = slate.trained(root,trials)
    checks = slate.disjoint(root,p,trials)
    rows = [audit(folder/str(s),s,models) for s in p['evaluation_seeds']]
    records,samples,slots = zip(*rows)
    matrix = {k:np.stack([r[k] for r in samples]) for k in models}
    result = confirmation(matrix,np.stack(slots))
    host = slate.host_check(root,stamp,p,trials,json.loads(json.dumps(details)),records)
    assert {x['code'] for x in host['training'].values()} == {p['training_code']}
    return dict(tasks=list(TASKS),lock=stamp,plan=p,disjoint=checks,training=details,
                evaluations=list(records),result=result,host=host)


if __name__ == '__main__':
    r,cmd,w = Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])
    assert w == REPEAT
    if cmd == 'freeze':
        freeze(r,[Path(x) for x in sys.argv[4:]])
    elif cmd == 'score':
        print(json.dumps(run(r,sys.argv[4],w),allow_nan=False,indent=2))
    elif cmd in ('training','test'):
        _,q,jobs = locked(r,sys.argv[4],w)
        report = slate.disjoint(r,q,jobs,evaluation=cmd=='test')
        print('EXACT_DISJOINT',len(report['reference_tables']),report['distinct_reference_states'],
              report['new_training_states'],report['new_states'])
    else:
        raise ValueError(cmd)

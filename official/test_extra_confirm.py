"""Use four published rejections and a synthetic fifth report. No held data."""
from contextlib import chdir, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import extra_confirm as extra
from extra_confirm import slate, PREVIOUS, REPEAT, result_line, winner, digest


def reject(fn):
    try:
        fn()
    except (AssertionError,ValueError,FileExistsError):
        return
    raise AssertionError('accepted invalid follow-up')


def example(rows):
    d = deepcopy(rows[4])
    p = d['plan']
    p.update(wave=5,method='broad',first_seeds=[86,88],
             evaluation_seeds=slate.tables(5))
    for r,seed in zip(d['evaluations'],p['evaluation_seeds'],strict=True):
        r['seed'] = seed
    # Synthetic data for checking order, labels, hashes and failure cases.
    t = d['result']
    a = d['evaluations'][0]['models']['m1']
    j = min(range(5),key=lambda i:a['by_task'][i])
    assert a['by_task'][j] <= 4094
    for record in (a,t['models']['m1']):
        record['success'] += 2
        record['by_task'][j] += 2
    t['net_success'][0] += 2
    assert t['net_success'] == [1,28]
    t['contrasts']['pooled']['macro'] = dict(pp=100*29/163840,interval=[.001,.1])
    t['passed'] = True
    return d


def test():
    folder = Path(__file__).resolve().parent
    rows = {}
    decisions = []
    arms = []
    for w,key in PREVIOUS.items():
        path = folder/(key+'.json')
        assert digest(path) == extra.LOCKS[key]
        rows[w] = json.loads(path.read_text())
        stamp = rows[w]['lock']
        arms.append((w,stamp))
        decisions.append(result_line(rows[w],w,stamp))
    assert [d['passed'] for d in decisions] == [False]*4
    reject(lambda:winner(decisions,arms))
    d = example(rows)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for w,r in [*rows.items(),(5,d)]:
            path = slate.folder_for(root,w)/'choice.json'
            path.parent.mkdir(parents=True)
            if w != 5:
                name = {1:'choice45',2:'choiceHistory45',3:'choiceScore49',4:'choiceWave4'}[w]
                path.write_bytes((folder/(name+'.json')).read_bytes())
                assert digest(path) == r['lock']
            else:
                screen = path.with_name('screen.json')
                screen.write_text('{}')
                r['plan'].update(screen=digest(screen),
                                 prior=[dict(wave=i,lock=h) for i,h in arms[1:]])
                path.write_text(json.dumps(r['plan']))
                d['lock'] = digest(path)
        arms.append((5,d['lock']))
        decisions.append(result_line(d,5,d['lock']))
        assert winner(decisions,arms)['method'] == 'broad'
        reject(lambda:winner(decisions[::-1],arms))
        reject(lambda:winner(decisions[:-1],arms))
        reject(lambda:winner(decisions+[decisions[-1]],arms+[(5,d['lock'])]))
        wrong = deepcopy(decisions)
        wrong[2]['passed'] = True
        reject(lambda:winner(wrong,arms))
        for key in ('passed','net','seed','count','model','interval','late'):
            bad = deepcopy(d)
            if key == 'passed':
                bad['result']['passed'] = False
            if key == 'net':
                bad['result']['net_success'][0] += 1
            if key == 'seed':
                bad['evaluations'][1]['seed'] += 1
            if key == 'count':
                bad['result']['models']['m2']['by_task'][1] -= 1
            if key == 'model':
                bad['evaluations'][2]['models']['c2']['sha'] = 'a'*64
            if key == 'interval':
                bad['result']['contrasts']['pooled']['macro']['interval'][0] = 0
            if key == 'late':
                bad['plan']['updates'] += 1
            reject(lambda:result_line(bad,5,d['lock']))
        payload = root/'confirmSynthetic53.json'
        payload.write_text(json.dumps(d))
        (root/'parallelStudy.json').write_text('{}')
        f = slate.folder_for(root,REPEAT)
        with chdir(root), patch.object(slate,'ADMITTED',tuple(arms)), \
             patch.object(slate,'initial_refs',return_value=[payload]), \
             patch.object(slate,'run',return_value=d), \
             patch.object(slate,'BASELINE',digest(root/'parallelStudy.json')), \
             patch.object(slate,'choose',side_effect=lambda *a:deepcopy(d['plan'])):
            reject(lambda:extra.lineage(root,[]))
            reject(lambda:extra.lineage(root,[payload,payload]))
            earlier = deepcopy(d)
            earlier['evaluations'][2]['models']['start']['record'] = '0'*64
            with patch.object(slate,'run',return_value=earlier):
                reject(lambda:extra.freeze(root,[payload]))
            assert not f.exists()
            with redirect_stdout(io.StringIO()):
                extra.freeze(root,[payload])
            key = digest(f/'choice.json')
            # Only the pending repeat can coexist with the admitted tests.
            reject(lambda:slate.locked(root,d['lock'],5))
            assert extra.candidate(root,key,REPEAT)[1]['method'] == 'broad'
            assert slate.ADMITTED == tuple(arms)
            stray = slate.folder_for(root,7)
            stray.mkdir()
            reject(lambda:extra.candidate(root,key,REPEAT))
            stray.rmdir()
            screen.write_text('[]')
            reject(lambda:extra.candidate(root,key,REPEAT))
            screen.write_text('{}')
            reject(lambda:extra.freeze(root,[payload]))
            reject(lambda:extra.locked(root,key,REPEAT))
            _,p,trials = extra.candidate(root,key,REPEAT)
            original = (f/'choice.json').read_bytes()
            for gains in ([20,40],[-4,10]):
                forged = deepcopy(p)
                forged['completed'][2].update(net=gains,interval=[.01,.1])
                (f/'choice.json').write_text(json.dumps(forged))
                modified = digest(f/'choice.json')
                reject(lambda:extra.candidate(root,modified,REPEAT))
                reject(lambda:extra.locked(root,modified,REPEAT))
            (f/'choice.json').write_bytes(original)
            assert p['repeat_of'] == 5 and p['primary_lock'] == d['lock']
            assert p['first_seeds'] == [186,188]
            assert p['evaluation_seeds'] == [2480000,2480100,2480200,2480300]
            assert {i:t.name for i,t in trials.items()} == dict(
                c1='ordinary',c2='ordinary',m1='broad',m2='broad')
            reject(lambda:extra.locked(root,key,5))
            reject(lambda:extra.locked(root,'a'*64,REPEAT))
            with patch.object(slate,'ADMITTED',tuple(arms+[(REPEAT,key)])):
                assert extra.locked(root,key,REPEAT)[1] == p
                reject(lambda:extra.locked(root,modified,REPEAT))
                with payload.open('a') as fp:
                    fp.write(' ')
                reject(lambda:extra.locked(root,key,REPEAT))
                payload.write_text(json.dumps(d))
                (f/'screen.json').write_bytes(payload.read_bytes()+b' ')
                reject(lambda:extra.locked(root,key,REPEAT))
    print('EXTRA_CONFIRM_OK')


if __name__ == '__main__':
    test()

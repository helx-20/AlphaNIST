"""Exercise ranking, slot alignment and reference checks without launching a job."""
from copy import deepcopy
import hashlib
from pathlib import Path
import numpy as np

from paired_development import (BASELINE, REF, SEEDS, START, TASKS, Trial,
                                compact, labels, reference, tally, uncertainty, validate)


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('bad development report accepted')


def example(base, order=('quarter','thin')):
    rows = []
    training = {k:compact(base['training'][k]) for k in ('c1','c2')}
    # Duplicate the published method under two labels to create an exact tie.
    for i,(k,(method,seed)) in enumerate(labels(order).items()):
        t = Trial(method,seed,1000)
        v = deepcopy(compact(base['training']['m'+k[1]]))
        v['stem'] = t.stem
        v['model']['sha'] = str(i)*64
        training[k] = v
    for raw in base['evaluations']:
        r = deepcopy(raw)
        r['models'] = {k:r['models'][k] for k in REF}
        for k in labels(order):
            stamp = hashlib.sha256((k+str(r['seed'])).encode()).hexdigest()
            r['models'][k] = dict(raw['models']['m'+k[1]],sha=training[k]['model']['sha'],
                                  record=stamp)
        rows.append(r)
    score = tally(rows,order)
    assert score['net'] == {name:27 for name in order}
    assert score['counts'][order[1]]['pairs'] == [-1,28]
    assert score['counts'][order[1]]['banks'] == [sum(j['net'] for j in row)
                                               for row in base['result']['switches']]
    assert score['counts'][order[1]]['tasks'][-1] == -55
    assert score['nomination'] == order[0]
    d = base['result']['contrasts']['pooled']
    sw = base['result']['switches']
    switches = {name:[[row[j][name] for row in sw] for j in range(2)]
                for name in ('won','lost')}
    return dict(wave=13,tasks=list(TASKS),order=list(order),first_seeds=list(SEEDS),
                selection_only=True,baseline=BASELINE,start=START,
                training=training,evaluations=rows,
                switches={k:deepcopy(switches) for k in order},
                contrasts=dict({k:d for k in order},second_minus_first={'macro':{'pp':0.}}),
                **score)


def test():
    b = reference(Path(__file__).resolve().parent/'confirmVariants52.json')
    data = example(b)
    order = data['order']
    assert validate(data,b,order) == 'quarter'
    reject(lambda:validate(data,b,order[::-1]))
    reject(lambda:labels(('thin','thin')))
    for case in range(16):
        d = deepcopy(data)
        if case == 0: d['evaluations'][1]['models']['c1']['record'] = 'a'*64
        if case == 1: d['counts']['thin']['cells'][0][2] += 1
        if case == 2: d['training']['a2']['ranks'][1]['seed'] += 1
        if case == 3: d['training']['a2']['total']['steps'] += 1
        if case == 4: d['switches']['quarter']['won'][1][2] -= 1
        if case == 5: d['nomination'] = 'thin'
        if case == 6: d['evaluations'][0]['models']['a2']['by_task'][1] += 1
        if case == 7: d['evaluations'][0]['initial'][1] = 'b'*64
        if case == 8: d['evaluations'][0]['models']['c2']['sha'] = 'b'*64
        if case == 9: d['evaluations'] = d['evaluations'][:-1]
        if case == 10: d['selection_only'] = False
        if case == 11:
            for kind in ('won','lost'):
                d['switches']['quarter'][kind][0][0] += 1000
        if case == 12: del d['evaluations'][0]['models']['a1']['record']
        if case == 13: d['evaluations'][0]['models']['a1']['record'] = 'z'*64
        if case == 14:
            d['evaluations'][1]['models']['a1']['record'] = d['evaluations'][2]['models']['a1']['record']
        if case == 15:
            m = d['evaluations'][0]['models']
            bound = min(20480-m['c1']['success'],m['a1']['success'])
            delta = bound+1-d['switches']['quarter']['won'][0][0]
            for kind in ('won','lost'):
                d['switches']['quarter'][kind][0][0] += delta
        reject(lambda:validate(d,b,order))
    rows = deepcopy(data['evaluations'])
    for row in rows:
        for k in labels(order):
            row['models'][k] = deepcopy(row['models']['c'+k[1]])
    assert tally(rows,order)['nomination'] is None
    for k,change,expect in [('a1',-1,None),('b2',5,'thin'),('a2',7,'quarter')]:
        e = rows[0]['models'][k]
        e['success'] += change
        e['macro'] = e['success']/20480
        e['by_task'][4] += change
        assert tally(rows,order)['nomination'] == expect
    shape = (4,5,4096)
    slots = np.broadcast_to(np.arange(4096)%100,shape)
    ys = {k:np.zeros(shape,dtype=np.uint8) for k in [*REF,*labels(order)]}
    ys['a1'][:] = ys['b2'][:] = ys['c1'][:] = 1
    gaps,switches = uncertainty(ys,slots,order,reps=100)
    assert gaps['second_minus_first']['macro']['interval'] == [0.,0.]
    assert switches['thin']['lost'] == [[20480]*4,[0]*4]
    assert switches['thin']['won'] == [[0]*4,[20480]*4]
    ys['a1'][0,0,0] = 2
    reject(lambda:uncertainty(ys,slots,order,reps=100))
    print('PAIRED_DEVELOPMENT_OK')


if __name__ == '__main__':
    test()

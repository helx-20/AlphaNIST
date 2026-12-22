"""Choose between two samplers on two matched seeds and four opened banks."""
from pathlib import Path
import json
import re
import shutil

import numpy as np

from five import TASKS
from joint_compare import verified
from parallel_report import check_stage, compact, evaluation_log, provenance
from search_scoring import audit, contrasts
from search_training import run as training
from search_trial import START, Trial
from state_risk import digest

BASELINE = '633c41ca6fe3c2e8162b88a9cd8415be1f7e0d34636636345a74f7275c5d8ceb'
SEEDS = (82,84)
BANKS = (2454000,2454100,2454200,2454300)
REF = ('start','c1','c2')
CANDIDATES = ('a1','a2','b1','b2')


def reference(file=Path('confirmVariants52.json')):
    assert digest(file) == BASELINE
    data = json.loads(file.read_text())
    assert data['tasks'] == list(TASKS)
    p = data['plan']
    assert p['start'] == START and p['control'] == 'ordinary' and p['wave'] == 4
    assert p['first_seeds'] == list(SEEDS) and p['evaluation_seeds'] == list(BANKS)
    assert [r['seed'] for r in data['evaluations']] == list(BANKS)
    return data


def labels(order):
    assert len(order) == len(set(order)) == 2 and 'ordinary' not in order
    return {k:(order[i//2],SEEDS[i%2]) for i,k in enumerate(CANDIDATES)}


def matched(base, record, index):
    ref = base['evaluations'][index]
    for key in ('seed','bank','initial','slots'):
        assert ref[key] == record[key]
    assert set(record['models']) == set(REF+CANDIDATES)
    for k in REF:
        assert ref['models'][k] == record['models'][k]


def tally(records, order):
    """All cells are equal in size. Select by the integer sum and the locked order."""
    labels(order)
    assert [r['seed'] for r in records] == list(BANKS)
    counts = {}
    for k in REF+CANDIDATES:
        cells = []
        for r in records:
            m = r['models'][k]
            col = m['by_task']
            assert len(col) == 5 and all(type(x) is int and 0 <= x <= 4096 for x in col)
            assert sum(col) == m['success'] and abs(m['macro']-m['success']/20480) < 1e-12
            cells.append(col)
        counts[k] = np.array(cells,dtype=np.int64)
    control = np.stack([counts['c1'],counts['c2']])
    by = {}
    net = {}
    for name,prefix in zip(order,'ab',strict=True):
        a = np.stack([counts[prefix+'1'],counts[prefix+'2']])
        d = a-control
        assert d.shape == (2,4,5)
        cells = d.sum(2)
        net[name] = int(cells.sum())
        by[name] = dict(cells=cells.tolist(),pairs=cells.sum(1).tolist(),
                        banks=cells.sum(0).tolist(),tasks=d.sum((0,1)).tolist(),
                        success=int(a.sum()),net=net[name],
                        pp=100*net[name]/163840)
    best = max(order,key=net.get)
    return dict(trials_per_arm=163840,control=int(control.sum()),
                start_success=int(counts['start'].sum()),counts=by,net=net,
                nomination=best if net[best]>0 else None)


def uncertainty(ys, slots, order, reps=5000):
    """Share the same slot draw across seed pairs, candidates and the control."""
    labels(order)
    assert slots.shape == (4,5,4096) and set(ys) == set(REF+CANDIDATES)
    assert all(x.shape == slots.shape and np.isin(x,[0,1]).all() for x in ys.values())
    delta = {}
    switches = {}
    for m,prefix in zip(order,'ab',strict=True):
        a = np.stack([ys[prefix+i].astype(np.int8)-ys['c'+i] for i in '12'])
        delta[m] = a.mean(0)
        switches[m] = dict(won=(a==1).sum((2,3)).tolist(),lost=(a==-1).sum((2,3)).tolist())
    delta['second_minus_first'] = delta[order[1]]-delta[order[0]]
    gap = contrasts(np.stack(list(delta.values()),axis=-1),slots,list(delta),reps=reps)
    return gap,switches


def validate(data, base, order):
    assert 13 <= data['wave'] < 30
    assert data['selection_only'] is True and data['baseline'] == BASELINE
    assert data['order'] == list(order) and data['tasks'] == list(TASKS)
    assert data['start'] == START and data['first_seeds'] == list(SEEDS)
    assert set(data['training']) == set(('c1','c2')+CANDIDATES)
    assert len({v['model']['sha'] for v in data['training'].values()}) == 6
    assert set(data['switches']) == set(order)
    for k in ('c1','c2'):
        assert data['training'][k] == compact(base['training'][k])
    for k,(m,seed) in labels(order).items():
        x = data['training'][k]
        c = data['training']['c'+k[1]]
        assert x['stem'] == Trial(m,seed,1000).stem
        assert x['ranks'] == c['ranks'] and x['initial_lr'] == c['initial_lr']
        assert x['entropy'] == x['solver_faults'] == 0
        assert x['updates'] == 1000 and x['total']['steps'] == 262144000
    score = tally(data['evaluations'],order)
    for name,value in score.items():
        assert data[name] == value
    fingerprints = set()
    for i,r in enumerate(data['evaluations']):
        matched(base,r,i)
        for k in REF+CANDIDATES:
            value = r['models'][k].get('record','')
            assert isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value)
            assert value not in fingerprints
            fingerprints.add(value)
        for k,train in data['training'].items():
            assert r['models'][k]['sha'] == train['model']['sha']
    def counts(prefix):
        return np.array([[r['models'][prefix+i]['success'] for r in data['evaluations']]
                         for i in '12'],dtype=np.int64)
    ctrl = counts('c')
    for m,prefix in zip(order,'ab',strict=True):
        row = score['counts'][m]
        method = counts(prefix)
        assert abs(data['contrasts'][m]['macro']['pp']-row['pp']) < 1e-10
        wins = data['switches'][m]
        a,b = (np.asarray(wins[k]) for k in ('won','lost'))
        assert a.shape == b.shape == (2,4) and a.dtype.kind == b.dtype.kind == 'i'
        assert (a>=0).all() and (a<=np.minimum(20480-ctrl,method)).all()
        assert (b>=0).all() and (b<=np.minimum(20480-method,ctrl)).all()
        assert (a-b).tolist() == row['cells']
    contrast = score['counts'][order[1]]['pp']-score['counts'][order[0]]['pp']
    assert abs(data['contrasts']['second_minus_first']['macro']['pp']-contrast) < 1e-10
    return score['nomination']


def directory(root,wave):
    assert 13 <= wave < 30
    return root/'development'/f'wave{wave}'


def prepare(root,wave):
    """Make private copies of the opened banks and controls, never edit the originals."""
    base = reference()
    dst = directory(root,wave)
    dst.mkdir(mode=0o700,parents=True,exist_ok=False)
    for i,s in enumerate(BANKS):
        src = root/'search45'/'wave4'/str(s)
        folder = dst/str(s)
        folder.mkdir(mode=0o700)
        ref = base['evaluations'][i]
        files = {'bank.pt':ref['bank']}
        for k in REF:
            files[k+'.json'] = ref['models'][k]['record']
            files[k+'-summary.json'] = base['host']['tests'][i][k]['summary']
        for file,sha in files.items():
            assert digest(src/file) == sha
            with (src/file).open('rb') as a, (folder/file).open('xb') as b:
                shutil.copyfileobj(a,b)
            assert digest(folder/file) == sha
        (folder/'bank.sha').write_text(ref['bank']+'\n')
    return dst


def study(root,wave,order,code):
    """Verify four runs and sixteen new evaluation logs on the training host."""
    base = reference()
    target = root/'target20'
    folder = directory(root,wave)
    start = Path(Path('stable.path').read_text().strip())
    assert digest(start) == START
    models = {'start':('start',start)}
    reports = {}
    launches = {}
    for j,s in enumerate(SEEDS,1):
        k = f'c{j}'
        trial = Trial('ordinary',s,1000)
        row = base['training'][k]
        assert row == json.loads(Path(trial.stem+'.json').read_text())
        log = Path(trial.stem+'.log')
        assert digest(log) == row['log']
        models[k] = (k,verified(log,54000))
        reports[k] = compact(row)
    for index,(k,(m,s)) in enumerate(labels(order).items()):
        t = Trial(m,s,1000)
        log = Path(t.stem+'.log')
        provenance(log.read_text().splitlines(),t,gpu=index*2,base=code)
        row = json.loads(Path(t.stem+'.json').read_text())
        assert row == json.loads(json.dumps(training(target,t),allow_nan=False))
        stage = Path('stage-'+t.stem+'.json')
        check_stage(json.loads(stage.read_text()),base['training']['c'+k[1]],row)
        launches[k] = dict(gpu=2*index,stage=digest(stage))
        reports[k] = compact(row)
        models[k] = (k,verified(log,54000))
    records,values,slots,tests = [],[],[],[]
    for i,s in enumerate(BANKS):
        f = folder/str(s)
        r,y,key = audit(f,s,models)
        matched(base,r,i)
        logs = {}
        assert (f/'bank.sha').read_text().strip() == r['bank']
        for k in CANDIDATES:
            b = r['models'][k]
            g = base['host']['tests'][i]['c'+k[1]]['gpu']
            assert g == 2*i+int(k[1])-1
            stem = f'dev{wave}-{s}-{k}'
            log = Path(stem+'.log')
            summary = digest(f/(k+'-summary.json'))
            evaluation_log(log.read_text().splitlines(),k,stem,b['sha'],r['bank'],
                           b['record'],summary,gpu=g,base=code,prefix='')
            logs[k] = dict(gpu=g,log=digest(log),summary=summary)
        tests.append(logs)
        records.append(r)
        values.append(y)
        slots.append(key)
    ys = {k:np.stack([y[k] for y in values]) for k in models}
    gaps,switches = uncertainty(ys,np.stack(slots),order)
    d = dict(wave=wave,tasks=list(TASKS),selection_only=True,baseline=BASELINE,
             order=list(order),first_seeds=list(SEEDS),start=START,
             training=reports,evaluations=records,contrasts=gaps,switches=switches,
             host=dict(code=code,training=launches,tests=tests),**tally(records,order))
    validate(d,base,order)
    return d

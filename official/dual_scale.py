"""Equal-cost two-rank comparison on the frozen 8741 validation bank."""
from ast import literal_eval
from pathlib import Path
import json
import sys
from dual_report import training
from matched import audit, compare, sha


def run(root, modes=('guided','split')):
    ref = json.loads(Path(__file__).with_name('dualCheck53.json').read_text())
    start = Path(Path('stable.path').read_text().strip())
    models = [start]
    keys = ['valid-53000']
    arms = {}
    classifier = sha(root.parent/'rollouts/StableScale10.pt')
    for mode in ('control', *modes):
        key = 'dualStableA' if mode == 'control' else mode+'DualStableA'
        log = Path(key+'.log')
        model, row = training(log, start, 2, mode, details=True)
        assert row['initial_lr'] == ref['dual']['initial_lr']
        if mode != 'control':
            assert {p['sha'] for p in row['probes'].values()} == {classifier}
        if mode == 'split':
            line, = [s for s in log.read_text().splitlines() if s.startswith('SPLIT_FINAL ')]
            counts = literal_eval(line.split(' ',3)[3])
            assert len(counts)==2 and min(counts)>0 and sum(counts)==row['splits']
            row['splits_by_rank'] = counts
        models.append(model)
        keys.append(key+'-54000')
        arms[mode] = row
    bank, stats, results, slots = audit(root, models, keys)
    assert bank == ref['bank'] and all(stats[k]==ref['stats'][k] for k in keys[:2])
    names = ['start', *arms]
    pairs = {name+'_minus_'+names[j]:compare(results[j],results[i],slots)
             for i,name in enumerate(names) for j in range(i)}
    assert pairs['control_minus_start']==ref['pairs']['dual_minus_start']
    return dict(bank=bank, stats=stats, pairs=pairs, training=arms)


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

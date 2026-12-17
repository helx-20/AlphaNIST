"""Aggregate the matched R16 sanity runs. Counts, not per-iteration averages."""
from pathlib import Path
import json
for mode in ['uniform', 'beta', 'risk', 'risk_iw']:
    d = Path('runs/pilot-' + mode)
    rows = list(map(json.loads, (d/'log.jsonl').read_text().splitlines()))
    assert len(rows) == 40 and rows[-1]['transitions'] == 327680
    ev = json.loads((d/'eval.json').read_text())
    n = sum(r['episodes'] for r in rows)
    if mode.startswith('risk'):
        assert n == rows[-1]['finished']
    print(mode, n, 'train wins', round(sum(r['episodes']*r['success'] for r in rows)),
          'eval wins', round(160*ev['overall']['mean']),
          'safety', round(160*ev['overall']['safety']),
          'by family', {k:round(v['n']*v['mean']) for k,v in ev['per_family'].items()},
          'visited', round(rows[-1]['visited'], 3),
          'min ESS frac', min(r.get('ess_frac',1) for r in rows))

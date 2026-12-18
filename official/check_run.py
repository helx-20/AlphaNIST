"""Check accounting and summarize pre-update KL probes in a pilot log."""
import ast
import re
import sys
from pathlib import Path

for path in sys.argv[1:]:
    s = Path(path).read_text()
    rows = re.findall(r'FILTER (\d+) ready (\d+) pending (\d+) faults (\d+) dropped_steps (\d+) clipped (\d+)',s)
    assert rows and 'Training time:' in s and 'SOFT ' in s
    total = accepted = dropped = faults = clipped = 0
    for row in rows:
        steps, n, pending, bad, discard, limited = map(int,row)
        total += steps
        accepted += n
        dropped += discard
        faults += bad
        clipped += limited
        assert total == accepted + dropped + pending
    probes = re.findall(r'AGE_KL (\[.*?\]) lr (\S+)',s)
    assert len(probes)==sum(int(row[1])>=4 for row in rows)
    print(path, len(rows), total, accepted, dropped, pending, faults, clipped, 'last lr before update',probes[-1][1])
    for age, group in enumerate(zip(*(ast.literal_eval(p[0]) for p in probes))):
        count = sum(n for n,_ in group)
        print('age',age,'sampled',count,'mean KL',sum(n*(k or 0) for n,k in group)/max(count,1))

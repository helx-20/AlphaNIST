"""Stop evidence for a failed attempt. No trajectories or checkpoints exported."""
from pathlib import Path
import hashlib
import re
import json
import sys


def inspect(w):
    tag='CleanBothgGrowplainS80U2000'
    name=w/f'{tag}.log'
    raw=name.read_bytes()
    s=raw.decode(errors='replace').splitlines()
    dropped='nefc overflow - please increase njmax beyond 384'
    first=next(k for k,x in enumerate(s) if x.strip()==dropped)
    warnings=[x for x in s if 'MJWarp capacity overflow:' in x]
    assert len(warnings)==1 and 'constraint rows (njmax) (1 local worlds; global world: False)' in warnings[0]
    assert sum(x=='CLEAN_BOUNDS 4096 384 262144' for x in s)==2
    assert any("AssertionError: ('physics capacity', 1)" in x for x in s[first:])
    assert not any(x.startswith('POOL_UPDATE ') for x in s[first:])
    for i in ('80','81'):
        assert [int(x.split()[2]) for x in s[:first] if x.startswith('POOL_UPDATE '+i+' ')]==list(range(1,510))
    out=(w/(tag+'.out')).read_text().splitlines()
    assert out[-1].startswith('STOP '+tag+' ') and not 'DONE' in out
    return dict(run=tag,sha_log=hashlib.sha256(raw).hexdigest(),sha_launch=hashlib.sha256(
                (w/('run'+tag+'.sh')).read_bytes()).hexdigest(),
                updates_before_stop=509,workers=2,lanes=4096,per_world_row_limit=384,
                rows_over_limit=True,local_worlds_at_first_warning=1,code=1,stage='NEFC',
                printed_count=sum(x.strip()==dropped for x in s),continued=False,
                used_in_training_or_test=False)


if __name__=='__main__':
    print(json.dumps(inspect(Path(sys.argv[1]))))

"""Immutable five-bank test suite shared by screening, long runs and seed replications."""
from hashlib import sha256
import json
import re
from pathlib import Path
import sys


STAMP='ccf820e9f61ee0e5c85583419b44aa92da5c54739a576b0141b22a5306c252d4'
SEEDS=(8741,2454000,2454100,2454200,2454300)
TASKS=('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')


def verify(result):
    """Check the actual five trial manifests, not only the claimed identifier."""
    assert result['manifest']==STAMP and result['slots']==37530 and result['trials']==102400
    if 'tasks' in result:
        assert tuple(result['tasks'])==TASKS
    rows=[{k:r[k] for k in ('seed','bank','initial','slots')} for r in result['records']]
    assert tuple(r['seed'] for r in rows)==SEEDS
    assert sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()==STAMP
    assert sum(sum(r['slots']) for r in rows)==37530 and all(len(r['initial'])==8 for r in rows)
    names=result['order']
    assert len(names)==len(set(names))>=2 and set(names)==set(result['totals'])
    for r in result['records']:
        assert set(r['models'])==set(names)
    def valid(v):
        return isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v) is not None
    seen=set()
    assert len({v['sha'] for v in result['totals'].values()})==len(names)
    for name in names:
        v=result['totals'][name]
        assert valid(v['sha'])
        parts=[r['models'][name] for r in result['records']]
        assert {p['sha'] for p in parts}=={v['sha']}
        for p in parts:
            sign=p.get('record')
            assert valid(sign) and sign not in seen
            seen.add(sign)
        for item,n in [(v,20480)]+[(p,4096) for p in parts]:
            assert all(len(item[k])==5 for k in ('by_task','safety','timeout'))
            assert sum(item['by_task'])==item['success']
            assert abs(item['macro']-item['success']/(5*n))<1.e-12
            for a,b,c in zip(item['by_task'],item['safety'],item['timeout']):
                assert all(type(i) is int and 0<=i<=n for i in (a,b,c)) and a+b+c==n
        for k in ('by_task','safety','timeout'):
            assert [sum(u) for u in zip(*(p[k] for p in parts))]==v[k]
    return rows


if __name__=='__main__':
    assert len(sys.argv)>1
    for path in map(Path,sys.argv[1:]):
        r=json.loads(path.read_bytes())
        verify(r)
        print('FIXED_FIVE_OK',path.name,STAMP[:8],len(r['order']))

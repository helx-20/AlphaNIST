"""Describe equal generator states and equal actions separately on the first 32 calls."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from grow_source import PARENTS
from grow_state import BANK,MATERIAL,REFERENCE,SEEDS,TRAIN,rollout,valid_sha
from cool_state import TRAIN as COOLED


def read(base,n):
    tag='SearchGrowplainS68U'+str(n)
    raw=(base/(tag+'.first')).read_bytes()
    lines=raw.decode().splitlines()
    def rows(key):
        return sorted(x for x in lines if x.startswith(key+' '))
    opened=n in (60,7000)
    head,=rows('HOST_RUN')
    assert head.split()[1]==tag and head.split()[-1]==(TRAIN if opened else COOLED)
    source=PARENTS['growplain']
    entropy=.006 if opened else 0.
    first=[]
    initial=[]
    for s in SEEDS:
        for event in (f"POOL_PARENT {s} {source['actor']} 58000 1160020 9699459072 {source['lr']}",
                      f"POOL_START {s} {REFERENCE} {MATERIAL} {source['table']}",
                      f"GROW_TABLE {s} {source['risk']} {source['table']} {source['ratio']}",
                      f'POOL_TABLE {s} {BANK} 262144',f'SEARCH_START {tag} {s} {entropy} {n}'):
            assert lines.count(event)==1
        start,=[x.split() for x in rows('TARGET_START') if x.startswith(f'TARGET_START control {s} ')]
        assert start[3]==BANK and valid_sha(start[4]) and float(start[5])<=1.e-4 and start[6:]==['0','age_zero']
        initial.append(start[4])
        batch,=[x.split()[2:] for x in rows('GROW_FIRST') if x.startswith(f'GROW_FIRST {s} ')]
        assert len(batch)==3 and all(valid_sha(z) for z in batch)
        first.append(batch)
    assert len(rows('POOL_UPDATE'))==2 and lines[-1] in rows('POOL_UPDATE')
    assert len(rows('AUDIT'))==1 and rows('AUDIT')[0].startswith('AUDIT 32 ')
    assert len(rows('GROW_FIRST'))==len(rows('TARGET_START'))==2
    actions=rollout(lines,SEEDS)
    saved=dict(sha=sha256(raw).hexdigest(),entropy=entropy,code=head.split()[-1],initial=initial,
               first=first,actions=actions,after_step=rows('AUDIT')[0].split(' lr ')[0])
    return saved


def compare(a,b):
    assert a['first']==b['first'] and a['initial']==b['initial']
    stats=[]
    for s,u,v in zip(SEEDS,a['actions'],b['actions'],strict=True):
        assert s==u['seed']==v['seed']
        row={'seed':s,'update_equal':u['update']==v['update']}
        for key in ('before','after','actions'):
            assert len(u[key])==len(v[key])==32
            row[key]=[i for i in range(32) if u[key][i]==v[key][i]]
        pairs=[(i,j) for i in range(32) for j in range(32)
               if u['before'][i]==v['before'][j] and u['after'][i]==v['after'][j]]
        row.update(pairs=pairs,offsets=sorted(Counter(i-j for i,j in pairs).items()),
                   adjacent=[sum(x==y for x,y in zip(k['after'][:-1],k['before'][1:],strict=True)) for k in (u,v)],
                   last=[k['after'][-1]==k['update'] for k in (u,v)])
        stats.append(row)
    return stats


def run(base,full=True):
    names=[60,7000]+([40,1000] if full else [])
    d={str(n):read(base,n) for n in names}
    comparisons=[('60','7000')]+([('40','1000'),('7000','1000')] if full else [])
    return dict(steps=32,order='left index minus right index',inputs=d,
                pairs={a+'_'+b:compare(d[a],d[b]) for a,b in comparisons})


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('pilot','both')
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='both'),indent=2,allow_nan=False))

from copy import deepcopy
import json
from pathlib import Path

from historical_split import counters,table, METHODS
from light_split import banner
from test_seed_selection import reject


if __name__=='__main__':
    f=dict(events=24,repeated=3,four=5,copies=34,drop_positions=[8,8,8,10],eligible=2534,cuts=21)
    d=dict(name='pulse',arm='tree',updates=1000,entropy=0,total=dict(steps=262144000),
           ranks=[dict(seed=s,forks=f) for s in (66,67)],solver_faults=0,
           trace=[dict(prefix_copies=42)],log='a',model=dict(sha='b'))
    lines=[f'LIGHT_TREE {s} {banner(4,100)} {820000+s}' for s in (66,67)]
    counts=['JOINT_COUNTS 32000 [34, 34] [21, 21]','SPLIT_FINAL 32000 68 [34, 34]']
    z=counters(d,lines+counts)
    assert z['first']==42 and z['copies']==68 and z['period']==4
    reject(lambda:counters(d,lines))
    reject(lambda:counters(d,lines+counts+counts))
    q=deepcopy(d)
    q['ranks'][0]['forks']['four']=4
    reject(lambda:counters(q,lines+counts))
    r=json.loads(Path(__file__).with_name('methodPairs53.json').read_bytes())['split_counts']
    assert tuple(r)==METHODS
    assert [r[k]['copies'] for k in METHODS]==[531676,559106,337605,189715,158559]
    assert '19.65%' in '\n'.join(table(r))
    r['pulse']['first']+=1
    reject(lambda:table(r))
    print('HISTORICAL_SPLIT_OK')

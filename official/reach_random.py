"""Compare logged CUDA state at sampling and separately compare the reset uniforms.

Revalidate both training releases. No policies, action vectors or RNG state bytes
are needed for the comparison, only the pointwise fingerprints.
"""
import json
from pathlib import Path
import re
import sys
from reach_source import source, key, digest

HERE=Path(__file__).resolve().parent
ARMS=('plain','tree')


def units(d,seed):
    assert len(d['initial'])==len(d['first'])==len(d['actions'])==2
    out=[]
    for j,v in enumerate(d['actions']):
        assert v['seed']==seed+j
        a,b,c=v['before'],v['after'],v['actions']
        assert len(a)==len(b)==len(c)==32 and len(d['first'][j])==3
        assert all(re.fullmatch('[0-9a-f]{64}',z) for z in a+b+c+[v['update'],d['initial'][j]]+d['first'][j])
        assert all(x!=y for x,y in zip(a,b))
        out.append(dict(seed=seed+j,initial=d['initial'][j],first=d['first'][j],
                        contiguous=sum(x==y for x,y in zip(b[:-1],a[1:])),last=b[-1]==v['update'],
                        before=a,after=b,actions=c))
    return out


def compare(x,y):
    assert x['seed']==y['seed']
    same=[a==b for a,b in zip(x['first'],y['first'],strict=True)]
    summary=dict(seed=x['seed'],uniform=same[0],slots=same[1],weights=same[2],
                 initial=x['initial']==y['initial'],common=len(set(x['before']+x['after'])&set(y['before']+y['after'])))
    for h in ('before','after','actions'):
        summary[h]=sum(a==b for a,b in zip(x[h],y[h],strict=True))
    summary['first_action']=x['actions'][0]==y['actions'][0]
    return summary


def group(cases):
    why={}
    for title,one,two in [('full','plain','tree'),('pilot','plain36','tree36'),
                          ('plain_repeat','plain36','plain'),('tree_repeat','tree36','tree')]:
        why[title]=[compare(a,b) for a,b in zip(cases[one],cases[two],strict=True)]
        for s in why[title]:
            assert s['uniform']
            if title.endswith('_repeat'):
                assert s['slots'] and s['weights'] and s['initial']
    return why


def run(root,k):
    cases={}
    receipts={}
    seed=72+(k-68)//2
    for m in ARMS:
        path,info=source(root,key(k,m,k+1))
        release=path.parent/'record.json'
        pilot=path.parent/'pilot.json'
        assert digest(release)==info['release'] and digest(pilot)==info['pilot']
        p,d=[json.loads(x.read_bytes()) for x in (pilot,release)]
        assert d['age']==1000*(k+1) and p['age']==1000*k+36
        assert p['start']==d['parent']==info['parent'] and p['stem']==d['stem'].replace('U5000','U36')
        assert digest(HERE/(p['stem']+'.json'))==info['pilot']
        for h,doc in ((m,d),(m+'36',p)):
            cases[h]=units(doc,seed)
            receipts[h]=dict(stem=doc['stem'],sha=info['pilot' if h.endswith('36') else 'release'],
                             log=doc['log'],parent=doc['parent'])
    return dict(start=k,inputs=receipts,comparisons=group(cases),checks={
        m:[dict(seed=x['seed'],continuous=x['contiguous'],before_update=x['last'],
                first=x['before'][0],last=x['after'][-1]) for x in rows] for m,rows in cases.items()})


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2))

"""Compare startup streams only. Never condition on future outcomes or retune random seeds."""
import hashlib
import json
from pathlib import Path
import re
import sys


def records(directory,tag,n):
    f=Path(directory)/(tag+'.log')
    rows=[]
    for x in f.open():
        if x.startswith(('HOST_RUN ','GROW_ACTION ','POOL_PARENT ','GLOBAL_MATERIAL ','POOL_TABLE ',
                         'CLEAN_FIRST ','CLEAN_TARGET ','GROW_BEFORE_UPDATE ','POOL_START ')):
            rows.append(x.split())
        if x.startswith('POOL_UPDATE ') and int(x.split()[2])>=2:
            break
    head,=[r for r in rows if r[0]=='HOST_RUN']
    assert head[1]==tag and len(head)==n+4
    data={}
    for k in ('GROW_ACTION','POOL_PARENT','GLOBAL_MATERIAL','POOL_TABLE','CLEAN_FIRST','CLEAN_TARGET',
              'GROW_BEFORE_UPDATE','POOL_START'):
        r=[y for y in rows if y[0]==k]
        if not r and k=='GLOBAL_MATERIAL':
            continue
        assert len(r)==(32 if k=='GROW_ACTION' else 1)*n,k
        assert set(y[1] for y in r)==set(map(str,range(96,96+n)))
        data[k]={i:[a[2:] for a in r if int(a[1])==i] for i in range(96,96+n)}
    return data,head[2:]


def compare(row,other,shared):
    x=row['GROW_ACTION']
    y=other['GROW_ACTION']
    ranks=set(x)&set(y)
    assert len(ranks) in (2,4,8)
    out={}
    for i in sorted(ranks):
        a,b=x[i],y[i]
        for k in ('POOL_PARENT',):
            assert row[k][i]==other[k][i]
        assert row['POOL_START'][i][0][1]==other['POOL_START'][i][0][1]
        if shared:
            assert row['POOL_START'][i]==other['POOL_START'][i]
            assert row['CLEAN_FIRST'][i]==other['CLEAN_FIRST'][i]
        count=[sum(p[k]==q[k] for p,q in zip(a,b,strict=True)) for k in (1,2,3)]
        shifts=[int(q[0])-int(p[0]) for p in a for q in b if p[1:3]==q[1:3]]
        direct=sum(p[1:3]==q[1:3] for p,q in zip(a,b,strict=True))
        assert direct==shifts.count(0)
        out[i]=dict(agree=count,paired=direct,overlap=len(shifts),offset=sorted(set(shifts)),
                    first_action=a[0][-1]==b[0][-1],first_ids=row['CLEAN_FIRST'][i][0][1]==other['CLEAN_FIRST'][i][0][1])
    return out


def validate(data):
    ranks={}
    for seed,z in data['GROW_ACTION'].items():
        assert [int(t[0]) for t in z]==list(range(32))
        assert all(len(t)==4 and all(re.fullmatch('[0-9a-f]{64}',s) for s in t[1:]) for t in z)
        assert len({t[1] for t in z})==32
        def stamp(seq):
            return hashlib.sha256(' '.join(seq).encode()).hexdigest()
        one=lambda name:data[name][seed][0]
        ranks[seed]=dict(first=one('CLEAN_FIRST'),rng=stamp([p for t in z for p in t[1:3]]),
                  actions=stamp(t[3] for t in z),initial_rng=z[0][1],
                  table=one('POOL_START')[-1],before_update=one('GROW_BEFORE_UPDATE')[0])
    for field in ('initial_rng','actions','rng'):
        assert len(set(t[field] for t in ranks.values()))==len(ranks)
    return ranks


def run(dirs,plan):
    starts={}
    pilots={}
    checked={}
    for v,(host,tag,n,ver,parent) in plan.items():
        pilot=tag.rsplit('U',1)[0]+'U8'
        a,b=[records(dirs[host],s,n) for s in (pilot,tag)]
        assert a[1]==b[1] and b[1][-1]==ver
        starts[v]=b[0]
        assert all(value[0][:3]==[parent,'113000','2260020'] for value in b[0]['POOL_PARENT'].values())
        assert a[0].keys()==b[0].keys()
        for k in a[0].keys()-{'GROW_ACTION','GROW_BEFORE_UPDATE'}:
            assert a[0][k]==b[0][k]
        pilots[v]=compare(a[0],b[0],True)
        checked[v]={'pilot':validate(a[0]),'run':validate(b[0])}
    pairs={}
    for i,u in enumerate(plan):
        for v in list(plan)[i+1:]:
            original=lambda arm:arm not in ('bx','gsx')
            pairs[u+'-'+v]=compare(starts[u],starts[v],original(u)==original(v))
    return dict(plan=plan,pilots=pilots,pairs=pairs,checked=checked)


if __name__=='__main__':
    print(json.dumps(run(dict(H=Path(sys.argv[1]),J=Path(sys.argv[2])),json.loads(sys.argv[3])),separators=(',',':')))

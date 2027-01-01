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


def compare(home,tag,n):
    assert re.fullmatch(r'Clean(Rows|Base)[a-z]+GrowplainS96U',tag)
    a,h=records(home,tag+'8',n)
    b,j=records(home,tag+'7000',n)
    assert h==j and a.keys()==b.keys()
    for k in set(a)-{'GROW_ACTION','GROW_BEFORE_UPDATE'}:
        assert a[k]==b[k],k
    cells=[]
    for i in range(96,96+n):
        x,y=[z['GROW_ACTION'][i] for z in (a,b)]
        for group in (x,y):
            assert [int(z[0]) for z in group]==list(range(32))
            assert all(len(z)==4 and all(re.fullmatch('[0-9a-f]{64}',r) for r in z[1:]) for z in group)
            assert len(set(z[1] for z in group))==32
        agree=[sum(u[k]==v[k] for u,v in zip(x,y)) for k in (1,2,3)]
        offsets=[int(t[0])-int(s[0]) for s in x for t in y if s[1:3]==t[1:3]]
        cells.append(dict(seed=i,same=agree,overlap=len(offsets),shift=sorted(set(offsets)),
                          first_action=x[0][-1]==y[0][-1],
                          before_update=a['GROW_BEFORE_UPDATE'][i]==b['GROW_BEFORE_UPDATE'][i]))
    return dict(tag=tag,ranks=n,version=h[-1],agreement=sorted(set(a)-{'GROW_ACTION','GROW_BEFORE_UPDATE'}),
                streams=cells)


if __name__=='__main__':
    print(json.dumps(compare(sys.argv[1],sys.argv[2],int(sys.argv[3]))))

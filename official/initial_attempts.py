"""Account for all failed starts before any optimizer step, without storing host logs."""
import json,re,sys
from pathlib import Path
from hashlib import sha256
from collections import Counter

ARMS={80:('Holdfour','Stepwise'),82:('Stayfresh','Stayback','Lateback','Stopback'),
      84:('Search','Stayfresh','Stayback'),86:('Search','Stayfresh','Stayback')}


def first(data,s):
    lines=data.decode().splitlines()
    def pick(tag,n):
        rows=[x.split()[1:] for x in lines if x.startswith(tag+' ')]
        if tag=='GROW_ACTION':
            rows=[x for x in rows if x[1]=='0']
        assert len(rows)==2 and sorted(r[0] for r in rows)==[str(s),str(s+1)]
        assert all(all(re.fullmatch('[0-9a-f]{64}',h) for h in row[-n:]) for row in rows)
        return [r[-n:] for r in sorted(rows)]
    return dict(slots=pick('GROW_FIRST',3),table=pick('GROW_TABLE',3),draw=pick('GROW_ACTION',3))


def reject(data,out,tag,s,expected):
    raw=data.decode().splitlines()
    assert out.decode().splitlines()[-1].startswith('STOP '+tag+' ')
    assert not any(x.startswith(('POOL_UPDATE ','SOLVER_FAULT','VERIFIED ','TRAIN_END ','STAGED ')) for x in raw)
    assert len([x for x in raw if x.startswith('AUDIT ')])<=1
    x=first(data,s)
    for k in ('slots','table'):
        assert x[k]==expected[k]
    failed=[]
    for row in raw:
        if not row.startswith('RESTART_INITIAL_MISMATCH '):
            continue
        _,id_,b,a,m=row.split()
        i=int(id_)-s
        assert i in (0,1) and i not in failed and b==a=='0' and m in '01'
        assert x['draw'][i][0]!=expected['draw'][i][0] and x['draw'][i][1]!=expected['draw'][i][1]
        failed.append(i)
    assert failed
    observed=[]
    for i,(x0,x1,_) in enumerate(x['draw']):
        y0,y1,_=expected['draw'][i]
        assert (x0!=y0)==(x1!=y1)
        if x0!=y0:
            observed.append(s+i)
    assert set(s+i for i in failed)<=set(observed)
    return dict(log=sha256(data).hexdigest(),stop=sha256(out).hexdigest(),mismatch=sorted(s+i for i in failed),
                observed=observed,before=[row[0] for row in x['draw']],after=[row[1] for row in x['draw']])


def arm(root,name,s,n):
    tag=f'{name}GrowplainS{s}U{n}'
    main=(root/(tag+'.log')).read_bytes()
    lines=main.decode().splitlines()
    assert (root/(tag+'.out')).read_text().splitlines()[-1]=='DONE'
    assert not any(x.startswith(('SOLVER_FAULT','RESTART_INITIAL_MISMATCH ')) for x in lines)
    assert sum(x.startswith('POOL_UPDATE ') for x in lines)==2*n
    production=first(main,s)
    a=(root/(tag+'.json')).read_bytes()
    receipt=json.loads(a)
    assert receipt['solver_faults']==0 and receipt['stem']==tag
    assert receipt['total']['steps']==262144*n
    assert production['draw']==[[r[k][0] for k in ('before','after','actions')] for r in receipt['actions']]
    history=[]
    paths=sorted(root.glob(tag+'.log.offset*'),key=lambda f:int(f.name.split('offset')[-1]))
    assert len(paths)==len(list(root.glob(tag+'.out.offset*')))
    for j,log in enumerate(paths,1):
        assert log.name==tag+f'.log.offset{j}'
        out=root/(tag+f'.out.offset{j}')
        history.append(reject(log.read_bytes(),out.read_bytes(),tag,s,production))
    counts=Counter(k for item in history for k in item['mismatch'])
    observed=Counter(k for item in history for k in item['observed'])
    return dict(tag=tag,seed=s,updates=n,receipt=sha256(a).hexdigest(),log=sha256(main).hexdigest(),
                history=history,failed=len(history),observed_counts={str(j):observed[j] for j in (s,s+1)},
                counts={str(j):counts[j] for j in (s,s+1)})


def report(root,s,name):
    assert name in ARMS[s]
    return [arm(root,name,s,n) for n in (36,4000)]


if __name__=='__main__':
    print(json.dumps(report(Path.cwd(),int(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))

"""Training draw audit for long continuations. Do not infer equal actions from equal RNG states."""
from pathlib import Path
from hashlib import sha256
import sys,json
from long_parent import ARMS,BANK,CODE88
from restart_stream import NAMES

CODES=('P','M','MR')
LABELS=dict(zip(CODES,ARMS.values(),strict=True))
END=(88,92,96,100)


def first(left,right):
    assert len(left)==len(right)==32
    return next((i for i,(x,y) in enumerate(zip(left,right,strict=True),1) if x!=y),None)


def comparisons(test,base,short,guarded):
    assert base['seed']==short['seed']==test['seed']
    def measure(v,k):
        x,y=test[k],v[k]
        return dict(first_change=first(x,y),matches=sum(i==j for i,j in zip(x,y,strict=True)))
    a,b=measure(base,'before'),measure(base,'after')
    p={k:measure(short,k) for k in ('before','after','actions')}
    if guarded:
        assert a['first_change']!=1 and b['first_change']!=1
        assert all(v['first_change']!=1 for v in p.values())
    return dict(seed=test['seed'],vs_plain_before=a,vs_plain_after=b,vs_pilot=p,
                vs_plain_at_update=test['update']==base['update'],
                guarded=guarded,first_action_matches_pilot=p['actions']['first_change']!=1)


def training_entry(entry,actor,m,a,audit):
    # The legacy evaluation for the original arm omitted the release revision.
    # Check the exact training file attested in next103plain92 before supplying it.
    if a==92 and m=='P':
        assert actor=='s92plain92' and 'code' not in entry
        assert audit=='25c8d626cd0e35efffe3c2b8bba6a38a0d48012e393ec5bea1bad49a6e1d3bdc'
        return dict(entry,code=CODE88)
    assert 'code' in entry
    return entry


def collect(root,a):
    assert type(a) is int and a in END
    k=a-4
    s=80+(k-84)//2
    info={}
    data={}
    def load(f):
        b=(root/f).read_bytes()
        info[f]=sha256(b).hexdigest()
        return json.loads(b)
    t=load(f'hundredPoint{a}.json')
    assert t['at']==a*1000 and t['order']==list(t['training']) and len(t['order'])==4
    for m,actor in zip(CODES,t['order'][1:],strict=True):
        name=NAMES[m] if a==88 else LABELS[m]
        stem=f'{name}GrowplainS{s}U'
        for n in (36,4000):
            r=load(stem+str(n)+'.json')
            assert r['stem']==stem+str(n) and r['age']==k*1000+n
            assert r['bank']==BANK and r['method']=='growplain' and r['parent']==r['start']
            assert r['entropy_off']==r['solver_faults']==0 and r['entropy_on']==n==r['updates']
            assert r['ticks']==32*n and r['total']['steps']==262144*n
            assert [x['seed'] for x in r['actions']]==[s,s+1]
            for x,v,w in zip(r['actions'],r['ranks'],r['first'],strict=True):
                assert x['seed']==v['seed'] and [v['stream'],v['batch0']]==w[:2]
                assert all(len(x[z])==32 for z in ('before','after','actions'))
                assert all(u!=v for u,v in zip(x['before'],x['after'],strict=True))
            data[m,n]=r
        trial=data[m,36]
        entry=training_entry(t['training'][actor],actor,m,a,info[stem+'4000.json'])
        assert info[stem+'36.json']==entry['pilot']
        assert entry['sha']==r['model']['sha'] and entry['log']==r['prefix']
        assert entry['sha']==t['totals'][actor]['sha']
        for u in ('age','code','initial','first','changes','parent','lr'):
            assert r[u]==entry[u],(m,u)
        for u in ('arm','sim','parent','initial_lr','first','initial','code'):
            assert r[u]==trial[u],(m,u)
    assert len({r['sim'] for r in data.values()})==1
    rows={}
    reference=data['P',4000]['actions']
    for m in CODES:
        guard=a>92 or a==92 and m!='P'
        rows[m]=[comparisons(u,v,w,guard) for u,v,w in zip(data[m,4000]['actions'],
                                        reference,data[m,36]['actions'],strict=True)]
    return dict(at=a*1000,inputs=info,rows=rows)


if __name__=='__main__':
    print(json.dumps(collect(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

"""Reconcile same-parent rollout fingerprints, before any claim about matched streams."""
from pathlib import Path
import sys,json
from hashlib import sha256
from restart_initial import trials

NAMES={'P':'Search','PR':'Backplain','M':'Mildbag','MR':'Backmild','D':'Deepbag','DR':'Backdeep',
       'F':'Holdfour','A':'Stepwise','00':'Stayfresh','01':'Lateback','10':'Stopback','11':'Stayback'}
PAIRS={'base':[('PR','P'),('MR','M'),('DR','D')],
       'clock':[('F','DR'),('A','DR'),('A','F')],
       'twin':[('01','00'),('11','10')]}
COLD=('MR','01','11')


def read(root,code,n,seed):
    f=root/(NAMES[code]+f'GrowplainS{seed}U{n}.json')
    b=f.read_bytes()
    a=json.loads(b)
    assert a['stem']==f.stem and a['age']==(88000 if seed==82 else 84000)+n
    assert a['ticks']==32*n and a['entropy_on']==n and a['solver_faults']==a['entropy_off']==0
    assert a['total']['steps']==n*262144 and a['method']=='growplain' and a['parent']==a['start']
    assert [r['seed'] for r in a['actions']]==[seed,seed+1]
    for r,u,x in zip(a['actions'],a['ranks'],a['first'],strict=True):
        assert r['seed']==u['seed'] and [u['stream'],u['batch0']]==x[:2]
        assert all(len(r[t])==32 for t in ('before','after','actions'))
    return a,f.name,sha256(b).hexdigest()


def compare(a,b):
    for k in ('initial','initial_lr','sim','parent','first','bank','method'):
        assert a[k]==b[k],k
    rows=[]
    for u,v in zip(a['actions'],b['actions'],strict=True):
        assert u['seed']==v['seed']
        def count(key):
            return sum(i==j for i,j in zip(u[key],v[key],strict=True))
        rows.append(dict(seed=u['seed'],same_initial_rng=u['before'][0]==v['before'][0],
                         same_initial_action=u['actions'][0]==v['actions'][0],
                         before_matches=count('before'),after_matches=count('after'),
                         same_pre_update=u['update']==v['update'],
                         common_prefix=next((i for i,(j,k) in enumerate(zip(u['actions'],v['actions'],strict=True))
                                             if j!=k),32)))
    return rows


def collect(root,stage,n):
    seed=82 if stage=='twin' else 80
    assert n in (36,4000)
    info={}
    checks={}
    data={}
    timing={}
    for l,r in PAIRS[stage]:
        for code in (l,r):
            if code in data:
                continue
            # The original DR formal run is the stream reference even for an F/A short trial.
            m=4000 if stage=='clock' and code=='DR' else n
            a,k,h=read(root,code,m,seed)
            info[k]=h
            data[code]=a
            tag=NAMES[code].lower()
            if stage!='base' and code!='DR':
                ref=trials(root,tag,n)
                for row in a['actions']:
                    x,y,z=ref[row['seed']]
                    assert (x,y)==(row['before'][0],row['after'][0])
                    assert z is None or z==row['actions'][0]
            if code in COLD:
                p=root/f'twinClock{tag}{n}.json'
                x=json.loads(p.read_bytes())
                assert x['sha']==h and x['actor']==a['model']['sha'] and x['parent']==a['parent']
                info[p.name]=sha256(p.read_bytes()).hexdigest()
                timing[code]=x
        first=checks[l+'_'+r]=compare(data[l],data[r])
        if stage!='base':
            assert all(t['same_initial_rng'] and t['same_initial_action'] for t in first)
    return dict(stage=stage,n=n,inputs=info,checks=checks,timing=timing)


if __name__=='__main__':
    folder,stage,n=sys.argv[1:]
    print(json.dumps(collect(Path(folder),stage,int(n)),indent=2,allow_nan=False))

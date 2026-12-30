"""Trace 32 steps and retain only comparisons that the T8/T24 design requires."""
from pathlib import Path
from hashlib import sha256
import sys,json
from hundred_stream import BANK,NAMES,LABELS,comparisons,training_entry
from sustain_parent import DATA as DIGEST

CODES=('P','M','MR','T8','T24')
END=(88,92)
STEMS={88:{**NAMES,'T8':'Lateeight','T24':'Latewide'},
       92:{**LABELS,'T8':'Susteight','T24':'Sustwide'}}


def extra(a,data):
    for n in (36,4000):
        for m in ('T8','T24'):
            r=data[m,n]
            ref=r['reference']
            assert ref['dataset']=='mildbag' and ref['copies']==DIGEST
            assert ref.get('recovery')==STEMS[a][m].lower()
            for test,p,m0,mr in zip(r['actions'],data['P',4000]['actions'],data['M',4000]['actions'],
                                     data['MR',4000]['actions'],strict=True):
                for k in ('before','after'):
                    assert test[k][0]==p[k][0]==m0[k][0]==mr[k][0]
                if a==88:
                    assert test['actions'][0]==mr['actions'][0]
        x,y=data['T8',n],data['T24',n]
        if a==88:
            assert x['parent']==y['parent']==data['P',n]['parent']
            assert x['initial']==y['initial']==data['MR',4000]['initial']
            assert x['first']==y['first']==data['MR',4000]['first']
            for t,u in zip(x['actions'],y['actions'],strict=True):
                assert t['actions'][0]==u['actions'][0]
        else:
            assert x['parent']!=y['parent']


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
    t=load('leadPoint88.json' if a==88 else 'sustainPoint92.json')
    assert t['at']==a*1000 and t['order']==list(t['training']) and len(t['order'])==6
    for m,actor in zip(CODES,t['order'][1:],strict=True):
        name=STEMS[a][m]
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
    extra(a,data)
    rows={}
    reference=data['P',4000]['actions']
    for m in CODES:
        guard=m in ('T8','T24') or a==92 and m!='P'
        rows[m]=[comparisons(u,v,w,guard) for u,v,w in zip(data[m,4000]['actions'],
                                        reference,data[m,36]['actions'],strict=True)]
    return dict(at=a*1000,inputs=info,rows=rows)


if __name__=='__main__':
    print(json.dumps(collect(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

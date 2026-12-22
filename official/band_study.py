"""Screen four reset proposals using fixed strata and online failure counts."""
import json
from pathlib import Path
import sys

from risk_bands import BANDS
from parallel_report import compact,provenance,signature
from search_trial import Trial,START,SAFETY
from state_risk import digest
from tune_study import compare,pick

CODE='55d009d8667f1bb11af717b49e2d1e871a511257'
CONFIG={'bandweak':(8,'safety'),'band':(32,'safety'),
        'bandfirm':(128,'safety'),'bandtotal':(32,'any')}
SLATE=tuple(CONFIG)
GPUS=dict(bandweak=0,band=2,bandfirm=4,bandtotal=6)
SEEDS=[102,104]
BANKS=[2459000,2459100,2459200,2459300]
PILOT='50d8049054a257b0ce4ce0a231ef2a9bcc4dee36e382d82da0c7122c142c6c65'


def nominate(counts):
    return pick(counts,SLATE)


def check_training(folder,t):
    assert t.name in CONFIG
    r=json.loads((folder/(t.stem+'.json')).read_text())
    path=folder/(t.stem+'.log')
    assert r['log']==digest(path)
    assert r['stem']==t.stem and r['name']==t.name and r['updates']==t.updates
    assert [i['seed'] for i in r['ranks']]==list(t.seeds)
    assert r['entropy']==t.entropy==0 and r['start']==START
    assert (r['proposal_mix'],r['half_life_updates'],r['stratum_prior'])==(.5,300,32)
    assert (r['slot_prior'],r['rank_by'])==CONFIG[t.name]==BANDS[t.name]
    if t.first==66:
        provenance(path.read_text().splitlines(),t,gpu=GPUS[t.name],base=CODE)
    else:
        assert t.first==966 and t.updates==128
    bound=2.
    for row in r['ranks']:
        b=row['band']
        assert b['model']==SAFETY and 0<=b['score_error']<=1.1e-5
        assert sum(map(sum,b['groups']))==8192
        for band in b['groups']:
            n=sum(band)
            edges=[(k*n+99)//100 for k in (0,1,5,10,25,50,100)]
            assert band==[j-i for i,j in zip(edges,edges[1:])]
        h=row['history']
        assert [z['first'] for z in h]==[0,*range(1950,32*t.updates+2,1600)]
        assert h[0]['max_ratio']==h[0]['min_ratio']==1
        assert all(0<z['min_ratio']<1<z['max_ratio']<=bound+1e-12 for z in h[1:])
    assert compact(r)['prefix_events']==0
    return r


def engineering(folder):
    """Pilot runs use only the first host. Confirmation pairs share the second host."""
    t=Trial('history',966,128)
    f=folder/(t.stem+'.json')
    assert digest(f)==PILOT
    ref=json.loads(f.read_text())
    assert ref['log']==digest(folder/(t.stem+'.log'))
    table={'history':compact(ref)}
    for m in SLATE:
        r=check_training(folder,Trial(m,966,128))
        assert signature(r)==signature(ref)
        assert all(r[k]==ref[k] for k in ('start','updates','initial_lr','entropy','solver_faults'))
        assert r['total']['steps']==ref['total']['steps']
        table[m]=dict(compact(r),bands=[z['band'] for z in r['ranks']])
    return table


def study(root):
    out=compare(root,57,SLATE,GPUS,CODE,check_training)
    out['settings']={k:dict(slot_prior=w,rank_by=label,proposal_mix=.5,half_life_updates=300,
                            stratum_prior=32) for k,(w,label) in CONFIG.items()}
    out['bands']={}
    for m in SLATE:
        t=Trial(m,66,1000)
        out['bands'][m]=[z['band'] for z in check_training(Path('.'),t)['ranks']]
    out['agreement']=agreement(out['bands'])
    return out


def agreement(bands):
    """Report across-run equality of the ranking inputs independently of outcomes."""
    out={}
    for field in ('feature_sha','probability_sha','group_sha'):
        keys=SLATE[:-1] if field=='group_sha' else SLATE
        out[field]=[len({bands[k][j][field] for k in keys})==1 for j in range(2)]
    return out


if __name__=='__main__':
    assert len(sys.argv)==3
    fn={'engineering':engineering,'study':study}[sys.argv[1]]
    print(json.dumps(fn(Path(sys.argv[2])),allow_nan=False,indent=2))

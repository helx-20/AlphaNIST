"""Nested sampling. Qualify solely against ordinary PPO and report both components."""
import json
from pathlib import Path
import sys
import numpy as np

from blend_starts import BLENDS,bound
from joint_compare import verified
from parallel_report import compact,provenance,signature
from score_split import SWEEP,scales,rule
from search_scoring import audit,contrasts
from search_trial import Trial,START
from state_risk import digest
from tune_study import compare,pick
from variant_study import BASELINE

CODE='243c7f99124837f53918fce686d6f0c08e8800e9'
CONFIG={'blendlow':(4,.25),'blendhigh':(4,.50),'widelow':(2,.25),'widehigh':(2,.50)}
SLATE=tuple(CONFIG)
GPUS=dict(blendlow=0,blendhigh=2,widelow=4,widehigh=6)
SEEDS=[94,96]
BANKS=[2457000,2457100,2457200,2457300]
PILOT='50d8049054a257b0ce4ce0a231ef2a9bcc4dee36e382d82da0c7122c142c6c65'
VARIANTS='21a8cdd8eef6de99866521098ced5c846f72d42b8ceac863017880327179cd28'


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
    assert (r['reset_divisor'],r['proposal_mix'])==CONFIG[t.name]==BLENDS[t.name]
    assert (r['reset_divisor'],r['divide_by_path'])==rule(t.name) and r['divide_by_path']
    assert r['scale_sha']==SWEEP and r['score_scales']==scales()
    assert r['path_limit']==32 and r['period']==1 and r['half_life_updates']==300
    if t.first==66:
        provenance(path.read_text().splitlines(),t,gpu=GPUS[t.name],base=CODE)
    else:
        assert t.first==966 and t.updates==128
    for row in r['ranks']:
        h=row['forks']['history']
        assert [z['first'] for z in h]==[0,*range(1950,32*t.updates+2,1600)]
        assert h[0]['max_ratio']==h[0]['min_ratio']==1
        for z in h[1:]:
            assert z['retained']>0 and z['issued']>0
            assert 0<z['min_ratio']<1<z['max_ratio']<=1/(1-r['proposal_mix'])+1.e-12
    c=compact(r)
    assert 0<c['prefix_events']<=c['prefix_copies']<=7*c['prefix_events']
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
        table[m]=compact(r)
    return table


def differences(arms,references,slots,reps=5000):
    assert tuple(arms)==SLATE and tuple(references)==('thin','history')
    assert slots.shape==(5,4096)
    assert all(i.shape==slots.shape and np.isin(i,[0,1]).all()
               for i in (*arms.values(),*references.values()))
    delta={m+'_minus_'+r:v.astype(np.int8)-z.astype(np.int8)
           for m,v in arms.items() for r,z in references.items()}
    out=contrasts(np.stack(list(delta.values()),axis=-1)[None],slots[None],list(delta),reps)
    for key,x in delta.items():
        v=out[key]
        v.update(won=int((x==1).sum()),lost=int((x==-1).sum()),net=int(x.sum()))
        assert v['won']-v['lost']==v['net']
        assert abs(100*v['net']/x.size-v['macro']['pp'])<1.e-10
    return out


def cross_check(root,screen):
    """Verify bank, draw, initialization and pinned records across study directories."""
    def read(folder,source,methods):
        paths={}
        for m in methods:
            tag=Trial(m,66,1000).stem
            paths[m]=(tag,verified(Path(tag+'.log'),54000))
        summary,y,ids=audit(root/f'study{folder}',8741,paths)
        for k in ('bank','seed','initial','slots'):
            assert summary[k]==screen['evaluation'][k]==source['evaluation'][k]
        for m,v in summary['models'].items():
            expected=source['evaluation']['models'][m]
            assert all(expected[k]==a for k,a in v.items())
            assert signature(source['training'][m])==signature(screen['training']['ordinary'])
        return y,ids
    arms,slots=read(55,screen,SLATE)
    refs={}
    for k,no,name,sha in [('thin',52,'variantStudy',VARIANTS),('history',51,'parallelStudy',BASELINE)]:
        f=Path(name+'.json')
        assert digest(f)==sha
        y,other=read(no,json.loads(f.read_text()),(k,))
        assert np.array_equal(slots,other)
        refs[k]=y[k]
    return differences(arms,refs,slots)


def study(root):
    out=compare(root,55,SLATE,GPUS,CODE,check_training)
    out['settings']={k:dict(reset_divisor=d,proposal_mix=m,weight_ceiling=bound(k))
                     for k,(d,m) in CONFIG.items()}
    out['components']=cross_check(root,out)
    out['variant_source']=VARIANTS
    return out


if __name__=='__main__':
    assert len(sys.argv)==3
    fn={'engineering':engineering,'study':study}[sys.argv[1]]
    print(json.dumps(fn(Path(sys.argv[2])),allow_nan=False,indent=2))

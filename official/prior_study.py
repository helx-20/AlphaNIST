"""Prespecified cell priors and cost exponents on the original training host."""
import json
from pathlib import Path
import sys

from slot_prior import PRIORS
from five import TASKS
from search_scoring import audit,SCREEN
from joint_compare import verified
from search_training import pair,run as train
from parallel_report import compact,signature,comparisons
from search_trial import Trial,START
from state_risk import digest
from tune_study import pick

CODE='edde1d4ddcd97d3896e4362e6f14fb0f2bf446d1'
BASELINE='95a9634f243eaa06f80f9cdbc1dc30f9c52da1deb1bb4998a57ca5c0fd73a1be'
CONFIG={'cellvar':(True,True,.5),'cell':(True,False,.5),
        'variance':(False,True,.5),'softcost':(True,False,.25)}
SLATE=tuple(CONFIG)
SEEDS=[98,100]
BANKS=[2458000,2458100,2458200,2458300]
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
    assert r['proposal_mix']==.5 and r['half_life_updates']==300
    assert (r['cell_prior'],r['variance_factor'],r['cost_exponent'])==CONFIG[t.name]==PRIORS[t.name]
    assert (t.first,t.updates) in ((966,128),(66,1000))
    bound=2
    for row in r['ranks']:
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
        table[m]=compact(r)
    return table


def baseline(row):
    """Normalize the pinned full report to the compact format for slate_confirm."""
    assert row['selection_only'] is True and row['updates']==1000 and row['steps']==262144000
    assert row['tasks']==list(TASKS)
    r=row['training']['ordinary']
    ref=row['evaluation']
    assert r['stem']==Trial('ordinary',66,1000).stem and r['start']==START
    assert ref['seed']==8741 and ref['bank']==SCREEN
    assert ref['models']['ordinary']['sha']==r['model']['sha']
    assert ref['models']['start']['sha']==START
    assert ref['models']['ordinary']['success']==20240
    return dict(start=START,training={'ordinary':compact(r)},evaluation=ref)


def original_screen(root,slate,check,settings,code):
    """Replay the four candidates against the same archived original-host control."""
    assert tuple(settings)==tuple(slate) and len(slate)==4 and 'ordinary' not in slate
    ref=Path('historyScreen.json')
    assert digest(ref)==BASELINE
    raw=json.loads(ref.read_text())
    base=baseline(raw)
    folder=root/'validation8741'
    start=Path(Path('stable.path').read_text().strip())
    assert digest(start)==START
    models={'start':('valid-53000',start)}
    rows,reports,logs={},{},{}
    for name in ('ordinary',*slate):
        t=Trial(name,66,1000)
        r=json.loads(json.dumps(train(root/'target20',t),allow_nan=False))
        f=Path(t.stem+'.json')
        assert r==json.loads(f.read_text())
        reports[name]=digest(f)
        if name=='ordinary':
            assert r==raw['training']['ordinary']
        else:
            assert r==check(Path('.'),t)
            pair(rows['ordinary'],r)
        rows[name]=r
        model=verified(Path(t.stem+'.log'),54000)
        assert digest(model)==r['model']['sha']
        key=t.stem+'-54000'
        log=Path('quick-'+key+'.log')
        lines=log.read_text().splitlines()
        assert lines.count(f'EVAL_VERIFIED {t.stem} 54000')==1
        assert sum(s.startswith('EVAL_DONE 2560 ') for s in lines)==8
        logs[name]=digest(log)
        models[name]=(key,model)
    summary,y,slots=audit(folder,8741,models)
    assert summary['seed']==8741 and summary['bank']==SCREEN
    for name in ('start','ordinary'):
        assert json.loads(json.dumps(summary['models'][name],allow_nan=False))==base['evaluation']['models'][name]
    net,nominee=pick({k:summary['models'][k]['success'] for k in rows},slate)
    paired=comparisons(y,slots,methods=('ordinary',*slate))
    for k,val in net.items():
        assert val==paired[k+'_minus_ordinary']['net']
    return dict(start=START,selection_only=True,tasks=list(TASKS),baseline=BASELINE,
                order=list(slate),training={k:compact(r) for k,r in rows.items()},
                reports=reports,evaluation=summary,paired=paired,net=net,nomination=nominee,
                settings=settings,
                evaluation_logs=logs,host='original',code=code)


def study(root):
    settings={k:dict(cell_prior=g,variance_factor=v,cost_exponent=e)
              for k,(g,v,e) in CONFIG.items()}
    return original_screen(root,SLATE,check_training,settings,CODE)


if __name__=='__main__':
    assert len(sys.argv)==3
    fn={'engineering':engineering,'study':study}[sys.argv[1]]
    print(json.dumps(fn(Path(sys.argv[2])),allow_nan=False,indent=2))

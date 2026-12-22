"""Compare all prespecified endpoints on the development bank only."""
from pathlib import Path
import json
import sys
import numpy as np
from five import TASKS
from action_tail import aggregate
from guard import limits
from joint_compare import verified
from light_report import START,STEPS
from search_trial import Trial
from search_scoring import audit,contrasts,SCREEN
from search_training import run as training,pair
from state_risk import digest,load


def select(net):
    """Two predeclared arms versus a shared control. Positive ties favor plain splits."""
    assert set(net)=={'split','mean'}
    if max(net.values())<=0:
        return None
    return 'split' if net['split']>=net['mean'] else 'mean'


def check_baseline(control,evaluation):
    """Verify the same training and per-trial references before scoring any new arm."""
    here=Path(__file__).parent
    lock=here/'choice45.json'
    path=here/'searchScreen.json'
    assert digest(lock)=='3ca25cb167822a512ee925a7e86708a31da82e101787ab26549780c2e63bb047'
    assert digest(path)==json.loads(lock.read_text())['screen']
    ref=json.loads(path.read_text())
    assert ref['selection_only'] and ref['updates']==1000 and ref['steps']==1000*STEPS
    assert json.loads(json.dumps(control,allow_nan=False))==ref['training']['ordinary']
    assert evaluation['bank']==ref['evaluation']['bank']==SCREEN
    for k in ('ordinary','ordinary_default','start'):
        assert json.loads(json.dumps(evaluation['models'][k],allow_nan=False))==ref['evaluation']['models'][k]


def screen(root,*,history=False,scored=False):
    assert not (history and scored)
    bank=root/'validation8741'
    assert digest(bank/'bank.pt')==SCREEN
    start=Path(Path('stable.path').read_text().strip())
    assert digest(start)==START
    old=verified(Path('LongControlStableA.log'),54000)
    models={'start':('valid-53000',start),'ordinary_default':('LongControlStableA-54000',old)}
    results={}
    method='score' if scored else 'history' if history else None
    methods=('ordinary',method) if method else ('ordinary','split','mean')
    for name in methods:
        t=Trial(name,66,1000)
        row=training(root/'target20',t)
        assert row['total']['steps']==1000*STEPS
        if name!='ordinary':
            pair(results['ordinary'],row)
        results[name]=row
        model=verified(Path(t.stem+'.log'),54000)
        assert digest(model)==row['model']['sha']
        key=t.stem+'-54000'
        lines=Path('quick-'+key+'.log').read_text().splitlines()
        assert f'EVAL_VERIFIED {t.stem} 54000' in lines
        assert sum(s.startswith('EVAL_DONE 2560 ') for s in lines)==8
        models[name]=(key,model)
    summary,y,slots=audit(bank,8741,models)
    if method:
        check_baseline(results['ordinary'],summary)
    baseline=load(start)['actor_state_dict']['distribution.std_param'].flatten()[:7].tolist()
    tails={}
    for key,r in results.items():
        data=json.loads((bank/(models[key][0]+'.json')).read_text())
        tails[key]=aggregate(data['trials'],baseline,r['model']['std'][:7],limits('cpu',.9).tolist())
    diffs={}
    for a in results:
        for b in models:
            if a==b:
                break
            diffs[a+'_minus_'+b]=y[a]-y[b]
    paired=contrasts(np.stack(list(diffs.values()),axis=-1)[None],slots[None],list(diffs))
    net={k:int(diffs[k+'_minus_ordinary'].sum()) for k in methods[1:]}
    if method:
        pick=method if net[method]>0 else None
    else:
        pick=select(net)
    for k,z in diffs.items():
        gap=paired[k]
        gap['won']=int((z==1).sum())
        gap['lost']=int((z==-1).sum())
        assert abs(100.*z.mean()-gap['macro']['pp'])<1.e-11
    return dict(tasks=list(TASKS),updates=1000,steps=1000*STEPS,selection_only=True,
                training=results,evaluation=summary,action_tails=tails,paired=paired,net=net,nomination=pick)


if __name__=='__main__':
    args=sys.argv[2:]
    assert args in ([],['history'],['score'])
    print(json.dumps(screen(Path(sys.argv[1]),history=args==['history'],scored=args==['score']),
                     allow_nan=False,indent=2))

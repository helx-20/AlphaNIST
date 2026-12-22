"""Bind the original-host three-pair diagnostic to completed trials and opened banks."""
import json
from pathlib import Path
import sys

from joint_compare import verified
from online_starts import options,PSEUDO,SPAN,CAP
from paired_development import reference,BANKS
from search_scoring import audit,SCREEN
from search_training import pair,run
from search_trial import Trial,START
from state_risk import digest

PAIRS=(66,70,72)
ARMS=('ordinary','history','long')
TABLES=(8741,*BANKS)
ORDER=(('long',66),('history',70),('long',70),('long',72),('history',72))
CODE='9fe5345f8951324f7f563d74e0438916c9460991'
OLD={
    'ordinary66':'da02a326fbf5791bcfa16e4509cc6d792af645338cf8d99c9015ba411a6b954b',
    'ordinary70':'aff30ecd9984e387bdb0528ad9a907d388402c45bb15b41d421fa82678582be2',
    'ordinary72':'df9fe1ee430edb16b85cae7c7fbb65ccfac67f80f3812ad5f1def2dd0686876f',
    'history66':'dbe502e014e7e3666d2d6ce4b161f59f0c372a3c64df865c8906c706e3038dcd'}
REVISIT='42418ad5d6a1e73b11c7dc252adc5fda278e11e25bd9f89dce4e73d588b8c976'


def grid():
    assert (PSEUDO,SPAN,CAP)==(32,1600,350)
    assert options('long')==(.5,900*32) and options('history')==(.5,300*32)
    t={a+str(s):Trial(a,s,1000) for s in PAIRS for a in ARMS}
    assert len(set(x.stem for x in t.values()))==9
    assert all(x.entropy==0. and x.arm=='control' for x in t.values())
    assert len(OLD)+len(ORDER)==len(t)
    assert set(t)==set(OLD)|{a+str(s) for a,s in ORDER}
    return t


def check(root,key):
    trial=grid()[key]
    f=Path(trial.stem+'.json')
    if key in OLD:
        assert digest(f)==OLD[key]
    r=json.loads(f.read_text())
    assert r==json.loads(json.dumps(run(root/'target20',trial),allow_nan=False))
    assert r['start']==START and r['solver_faults']==0
    assert r['total']['steps']==262144000 and r['entropy']==0.
    path=verified(Path(trial.stem+'.log'),54000)
    assert digest(path)==r['model']['sha']
    return r,path


def design(root):
    w4=reference()
    folder=root/'revisit53'
    ref=Path('revisitOriginal.json')
    assert digest(ref)==REVISIT
    opened=json.loads(ref.read_text())['evaluation']
    history=json.loads(Path('historyScreen.json').read_text())['evaluation']
    tr=grid()
    entries={}
    anchors={}
    for k in OLD:
        record,path=check(root,k)
        entries[k]=record
        if k=='history66':
            original='validation8741'
            prefix=tr[k].stem+'-54000'
            r=history
            label='history'
        else:
            original='revisit53'
            prefix=tr[k].stem
            r=opened
            label='ordinary' if k=='ordinary66' else 'c'+str(tr[k].first)
        out,_,_=audit(root/original,8741,{k:(prefix,path)})
        assert out['models'][k]==r['models'][label]
        for field in ('initial','slots','seed','bank'):
            assert out[field]==opened[field]==history[field]
        anchors[k]=dict(directory=original,stem=prefix,model=out['models'][k]['sha'],
                        record=out['models'][k]['record'])
    pair(entries['ordinary66'],entries['history66'])
    assert digest(folder/'bank.pt')==SCREEN
    sources=[dict(seed=8741,bank=SCREEN,initial=opened['initial'],slots=opened['slots'])]
    for i,seed in enumerate(BANKS):
        p=root/'search45'/'wave4'/str(seed)
        r=w4['evaluations'][i]
        assert digest(p/'bank.pt')==r['bank'] and seed==r['seed']
        sources.append({k:r[k] for k in sources[0]})
    assert len({x['bank'] for x in sources})==5
    return dict(code=CODE,start=START,pairs=PAIRS,steps=262144000,order=[a+str(s) for a,s in ORDER],
                stems={k:t.stem for k,t in tr.items()},estimates=['long-history','long-ordinary','history-ordinary'],
                reports=OLD,reuse=anchors,banks=sources,slots=sum(sum(v['slots']) for v in sources))


if __name__=='__main__':
    assert len(sys.argv)==2
    print(json.dumps(design(Path(sys.argv[1])),indent=2,allow_nan=False))

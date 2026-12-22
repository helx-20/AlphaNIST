"""Vary RJ45 copy room and keep all five tasks in the decision rule."""
from pathlib import Path
import sys
import json

from five import TASKS
from parallel_report import compact
from prior_study import BASELINE,baseline,original_screen
from score_split import SWEEP,scales,rule
from search_training import pair
from search_trial import Trial,START,SAFETY
from state_risk import digest
from task_capacity import CAPS
from tune_study import pick


CODE='27ad9080a90c965b448ec0b3804697f6197c849e'
PILOT='afd552a4645536da376a9302a5e05af4bd01903b810e4bb6d86d56c8aa7fe628'
CONFIG={'exceptplug':[4,4,4,4,0], 'lowplug':[4,4,4,4,8],
        'onlyplug':[0,0,0,0,4], 'eighth':[8,8,8,8,8]}
SLATE=tuple(CONFIG)
SEEDS=[110,112]
BANKS=[2461000,2461100,2461200,2461300]


def nominate(counts):
    return pick(counts,SLATE)


def budget(r,method):
    d=CONFIG[method]
    assert r['reset_divisor']==d==list(CAPS[method])
    assert r['divide_by_path'] is True and rule(method)==(d,True)
    assert r['period']==1 and r['path_limit']==32 and r['scale_sha']==SWEEP
    assert r['score_scales']==scales() and 'proposal_mix' not in r
    for row in r['ranks']:
        f=row['forks']
        assert len(f['by_task'])==len(TASKS)==len(d)
        assert f['copies']==sum(z[2] for z in f['by_task'])
        for limit,(offered,demand,used) in zip(d,f['by_task'],strict=True):
            assert offered>0 and demand>=0 and 0<=used<=demand
            if limit==0:
                assert used==0
            else:
                assert used<=offered//limit
                if r['updates']==1000:
                    assert used>0


def check_training(folder,t):
    assert t.name in SLATE and (t.first,t.updates) in ((966,36),(66,1000))
    r=json.loads((folder/(t.stem+'.json')).read_text())
    path=folder/(t.stem+'.log')
    assert r['log']==digest(path)
    assert r['stem']==t.stem and r['name']==t.name and r['updates']==t.updates
    assert [z['seed'] for z in r['ranks']]==list(t.seeds)
    assert r['entropy']==t.entropy==0 and r['start']==START
    budget(r,t.name)
    assert compact(r)['prefix_events']>0
    return r


def engineering(folder):
    t=Trial('ordinary',966,36)
    f=folder/(t.stem+'.json')
    assert digest(f)==PILOT
    ref=json.loads(f.read_text())
    assert ref['log']==digest(folder/(t.stem+'.log'))
    table={'ordinary':compact(ref)}
    for method in SLATE:
        r=check_training(folder,Trial(method,966,36))
        pair(ref,r)
        table[method]=compact(r)
    return table


def study(root):
    settings={k:dict(reset_divisor=v,divide_by_path=True,classifier=SAFETY) for k,v in CONFIG.items()}
    return original_screen(root,SLATE,check_training,settings,CODE)


if __name__=='__main__':
    assert len(sys.argv)==3
    fn={'engineering':engineering,'study':study}[sys.argv[1]]
    print(json.dumps(fn(Path(sys.argv[2])),allow_nan=False,indent=2))

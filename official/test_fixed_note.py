"""All verdicts, invalid estimates and signatures. No synthetic evaluation files."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
from fixed_note import confirm,outcome,render,row
from fixed_stats import family,REPS,SEED,SIZES
from fixed_panel import AGES,label,PLAIN,FORK
from test_fixed_build import reject


def calc(y):
    x=np.array(y)
    v=np.random.default_rng(381).normal(size=(REPS,8))*.00008
    return dict(seed=SEED,reps=REPS,clusters=SIZES,**family(x/1024,v+x/1024))


def run():
    for y,phrase in [(np.arange(1,9),'有加速迹象'),(np.full(8,2),'八点平均领先'),
                     (np.full(8,-1),'较低'),(np.zeros(8),'含零')]:
        stats=calc(y)
        assert phrase in confirm(stats,y)
        u=deepcopy(stats)
        u['average']=not stats['average']
        reject(lambda:confirm(u,y))
        u=deepcopy(stats)
        u['rows']['slope']['joint'][1]+=.0001
        reject(lambda:confirm(u,y))
        v={a:(100000,100000+x,dict(clean=x,safety=0,timeout=-x),[0,x,0,0,0])
           for a,x in zip(AGES,y.astype(int),strict=True)}
        assert phrase in render('十档',v,stats)
        assert '尚未' in render('逐槽',{73:v[73]},None)
        assert '(fixedCurve80.png)' not in render('逐槽',v,None)
        assert render('逐槽',v,stats).count('(fixedCurve80.png)')==1
    assert '无法判定' in outcome(family(np.zeros(8),np.zeros((100,8))))
    assert '尚未' in outcome(None)
    print('FIXED_VERDICT_OK')


def history(path):
    d=json.loads(path.read_bytes())
    a,=d['ages']
    plain,_,arm=d['order']
    t={label(PLAIN,a):d['totals'][plain],label(FORK,a):d['totals'][arm]}
    pair=d['pairs']['sprint_plain'][str(a)]
    _,_,v,_=row(a,t,pair)
    assert v['clean']==37
    bad=deepcopy(pair)
    bad['safety']['by_task'][1]+=1
    reject(lambda:row(a,t,bad))
    print('FIXED_NOTE_OLD_PAIR_OK')


if __name__=='__main__':
    run()
    if len(sys.argv)>1:
        history(Path(sys.argv[1])/'sprintPoint76.json')

"""Measure all used lanes and mature binary outcomes. The control computes the same scores but makes no copies."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import renew_binary as binary
from renew_gate import audit as opportunity
from renew_time import read_log
from renew_traffic import digest,load,summarize,combine,TASKS,W
from fixed_compare import summary
from fixed_draw import TAGS,CAP,admitted
from fixed_integrity import capacity

AGES=((0,1),(8,32),(32,64),(64,96),(96,129))


def prices(z,shadow):
    possible=capacity(z,shadow)
    used=int(z[:,3].sum())
    full=z.copy()
    full[:,3]=np.minimum(z[:,2],z[:,1]//2)
    counts=opportunity(full,True,limit=CAP)
    assert counts.pop('chosen')==possible
    # These describe immediate opportunities on this arm's own history. A shadow
    # nomination never changes the eligibility of that start at a later time.
    counts['possible_empty']=counts.pop('empty')
    counts['possible_full']=counts.pop('at_capacity')
    counts['actual_empty']=int((z[:,3]==0).sum())
    counts['actual_full']=int((z[:,3]==CAP).sum())
    assert counts['actual_empty']==(len(z) if shadow else counts['possible_empty'])
    assert counts['actual_full']==(0 if shadow else counts['possible_full'])
    counts['possible']=possible
    counts['actual']=used
    counts['shadow']=possible-used
    return counts


def unit(folder,r,n,shadow):
    s=r['seed']
    def take(name,key):
        f=folder/f'{name}-{s}.pt'
        assert digest(f)==r[key]
        return load(f)
    d=take('tree','record')
    tape=take('pool','tape')
    failed=take('coverage-tree','coverage')['rows'].numpy()
    at,slots=d['draw_summary']['resets'].numpy().astype(np.int64).T
    task=d['slots']['cells'].numpy()%5
    moves=tape['moves'].numpy().astype(np.int64)
    pressure=prices(tape['budget'].numpy(),shadow)
    assert pressure['checks']==n*4-1
    b=r['branches']
    assert pressure['possible']==b['potential'] and pressure['actual']==b['copies']==b['skipped']==len(moves)
    x=summarize(moves,tape['selected'].numpy(),task,at,failed,n*32,slots,detail=True,minimum=8,margin=342)
    for j,m in enumerate(x):
        assert (m['raw'],m['safety'])==tuple(r['by_task'][j][2:4])
        assert abs(m['weighted']-r['weighted_by_task'][j][2])<1.e-6
        m['total_steps']=r['by_task'][j][0]
    z=combine(x)
    assert z['total_steps']==n*32*W and z['safety']==r['safety']
    assert z['raw']==r['raw_failures']==z['roots']+z['extra']
    assert z['roots']==r['unique_failed_starts'] and z['acted']==b['acted']
    assert z['selected']==z['replaced']==pressure['actual']
    assert [m['selected'] for m in x]==b['by_task']
    assert z['steps']==b['second']['steps'] and z['censored']==b['second']['censored']
    assert z['cross_steps']==b['second']['steps_past_block'] and z['original_steps']==b['original']['steps']
    assert z['acted']+z['replaced']==int((at<n*32*W).sum())
    return dict(seed=s,traffic=x,pressure=pressure,draws=len(slots),post_final=int((at>=n*32*W).sum()))


def close(arm,shadow,n):
    z=arm['total']
    b=arm['mature']
    o=arm['opportunities']
    assert o['checks']==2*(4*n-1)
    assert o['nominal']==CAP*o['checks']==sum(o[k] for k in
           ('limited_by_age_or_history','limited_by_space','vetoes','shadow','actual'))
    assert o['possible']==o['shadow']+o['actual']>0
    assert (o['actual']==0)==shadow and (o['shadow']==0)!=shadow
    assert o['actual_empty']==(o['checks'] if shadow else o['possible_empty'])
    assert o['actual_full']==(0 if shadow else o['possible_full'])
    assert z['total_steps']==2*W*32*n
    assert z['selected']==o['actual']==z['replaced']
    assert z['acted']+z['selected']+arm['post_final']==arm['draws']
    assert z['raw']==z['roots']+z['extra'] and z['safety']<=z['raw']
    assert 0<=z['cross_steps']<=z['steps']<=z['total_steps'] and (z['steps']==0)==shadow
    assert 0<b['roots']<=z['acted'] and 0<=b['split']<=z['selected']
    assert 0<=b['actual_copy']<=z['steps'] and 0<=b['raw']<=z['raw']
    assert 0<=b['both']<=z['extra'] and b['opposite']+b['both']<=b['split']
    assert len(arm['ages'])==len(AGES)
    for i,a in enumerate(arm['ages']):
        assert a['split']==(a['roots'] if i else 0)
        assert np.isclose(a['once']-a['twice'],a['opposite_w2']/4,atol=1.e-8,rtol=1.e-10)
        if i:
            assert a['raw']==a['opposite']+2*a['both']
    for table in ('ages','periods','tasks'):
        for k,t in binary.total(arm[table]).items():
            np.testing.assert_allclose(t,b[k],atol=1.e-7,rtol=1.e-10)


def run(root,source,first,n):
    assert first in (74,76) and n in (36,4000)
    receipt=Path(f'fixedCompareS{first}U{n}.json')
    match=json.loads(receipt.read_bytes())
    pin=digest(source)
    g=json.loads(source.read_bytes())
    admitted(g)
    law=g['selected']
    assert (match['gate'],match['law'],match['first'],match['updates'])==(pin,law,first,n)
    assert len(match['comparison'])==len(match['inputs'])==len(match['arms'])==2
    arms={}
    for i,tag in enumerate(TAGS):
        d,h=summary(first,n,tag,pin,g)
        assert match['inputs'][i]==h and match['arms'][i]==d['stem'] and d['arm']=='tree'
        assert [r['seed'] for r in d['ranks']]==[first,first+1]
        shadow=i==0
        folder=root/'target20'/'search'/d['stem']
        used=[unit(folder,r,n,shadow) for r in d['ranks']]
        labels=[binary.worker(folder,r,'tree',n,minimum=8,save_age=True) for r in d['ranks']]
        for a,b,u in zip(used,labels,match['comparison'],strict=True):
            assert a['draws']==b['n']>=u['resets'] and a['seed']==b['seed']==u['seed']
            assert a['pressure']['actual']==u['copies'][i] and a['pressure']['possible']==u['potential'][i]
            assert combine(a['traffic'])['steps']==u['extra_steps'][i]
        def merge(key):
            return [binary.total(t) for t in zip(*(v[key] for v in labels),strict=True)]
        traffic=[combine(t) for t in zip(*(v['traffic'] for v in used),strict=True)]
        row=dict(input=h,start=d['start'],model=d['model'],code=d['code'],
                 draws=sum(v['draws'] for v in used),post_final=sum(v['post_final'] for v in used),
                 by_task=traffic,total=combine(traffic),opportunities=combine([v['pressure'] for v in used]),
                 tasks=merge('tasks'),periods=merge('periods'),ages=merge('age_parts'))
        row['mature']=binary.finish(binary.total(row['tasks']))
        assert row['total']['raw']==d['total']['failed'] and row['total']['safety']==d['total']['safety']
        assert row['total']['roots']==d['total']['unique_failed_starts']
        if n==4000:
            row['time']=read_log(Path.cwd(),d['stem'],end=d['age'])
            assert row['time']['proof']==h and row['time']['model']==d['model']
        close(row,shadow,n)
        arms[tag]=row
    return dict(gate=pin,law=law,comparison=digest(receipt),first=first,updates=n,
                tasks=TASKS,bands=AGES,maturity=350,split_margin=342,arms=arms)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])),
                     indent=1,allow_nan=False))

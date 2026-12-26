"""Account for the actual common lifetime of each paired branch and mirror the old ledger."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from sprint_ledger import audit,parents,config,AGES
from renew_traffic import digest,load,W,TASKS,combine,summarize,duration
from renew_time import read_log
import renew_gate as gate
import renew_binary as binary

GATE='1c847d940007ec7b6ff06e7c61cbf540a9545421173c2f3d6062a511bc1d12b5'
CAP=40
HISTORY={74:'46f552993fd6ba75e21e2487992975bca1d56415d2ae4825324cf7c30f0dd115',
         76:'e26020a371a12d4c341d832247c3808560a7daeeb7ab3b295f7abb502f6b8d1b'}


def occupancy(at,ticks,moves,task):
    """Credit simultaneous action through and including the first terminal step."""
    tick,src,dst=moves.T[:3]
    assert tick.min()>=8 and tick.max()<ticks and np.all(tick%8==0)
    assert src.shape==task.shape and np.all((task>=0)&(task<5))
    events=np.sort((at%W)*(ticks+2)+at//W)
    a,x=duration(events,ticks,tick,src,maximum=342)
    b,y=duration(events,ticks,tick,dst,maximum=342)
    common=np.minimum(a,b)
    end1=x&(a==common)
    end2=y&(b==common)
    end=end1|end2
    cross=(tick+common-1)//32-tick//32
    first=np.minimum(common,32-tick%32)
    assert np.all(end|(tick+common==ticks))
    assert np.array_equal(first<common,cross>0)
    def add(i):
        def cnt(z):
            return int(z[i].sum())
        r=dict(count=int(i.sum()),paired=cnt(common),same_block=cnt(first),
               past_block=cnt(common-first),past_pairs=cnt(cross>0),crossed=cnt(cross),
               exits=cnt(end),active=cnt(~end),src_end=cnt(end1),dst_end=cnt(end2),both=cnt(end1&end2),
               source=cnt(a),copy=cnt(b),source_alone=cnt(a-common),copy_alone=cnt(b-common))
        assert r['source_alone']+r['copy_alone']==cnt(np.abs(a-b))
        return r
    return [add(task==i) for i in range(5)]


def compare_pairing(measured,observed,visits):
    for key in ('count','paired','crossed','exits','active','src_end','dst_end','both'):
        assert measured[key]==observed[key],key
    assert 0<=observed['error']<2.e-5 and observed['matched']>0
    assert measured['source']==visits['original_steps'] and measured['copy']==visits['steps']
    assert measured['count']==visits['selected'] and measured['past_block']<=visits['cross_steps']
    assert measured['count']==measured['active']+measured['exits']
    assert measured['exits']==measured['src_end']+measured['dst_end']-measured['both']
    assert measured['paired']==measured['same_block']+measured['past_block']
    assert measured['paired']==measured['source']-measured['source_alone']
    assert measured['paired']==measured['copy']-measured['copy_alone']


def unit(folder,r,n,observed):
    ticks=n*32
    seed=r['seed']
    def take(stem,key):
        p=folder/f'{stem}-{seed}.pt'
        assert digest(p)==r[key]
        return load(p)
    d=take('tree','record')
    p=take('pool','tape')
    failures=take('coverage-tree','coverage')['rows'].numpy()
    at,slots=d['draw_summary']['resets'].numpy().astype(np.int64).T
    target=d['slots']['cells'].numpy()%5
    moves=p['moves'].numpy().astype(np.int64)
    z=p['budget'].numpy()
    counts=gate.audit(z,True,limit=CAP)
    b=r['branches']
    assert counts['checks']==n*4-1==b['decisions']
    assert counts['chosen']==b['copies']==b['skipped']==len(moves)
    assert counts['empty']==b['empty']
    np.testing.assert_array_equal(np.bincount(moves[:,0]//8,minlength=len(z)+1),np.r_[0,z[:,3]])
    parts=summarize(moves,p['selected'].numpy(),target,at,failures,ticks,slots,
                    detail=True,minimum=8,margin=342)
    for j,m in enumerate(parts):
        assert (m['raw'],m['safety'])==tuple(r['by_task'][j][2:4])
        assert abs(m['weighted']-r['weighted_by_task'][j][2])<1.e-6
        m['total_steps']=r['by_task'][j][0]
    t=combine(parts)
    assert t['total_steps']==ticks*W and t['safety']==r['safety']
    assert t['raw']==r['raw_failures']==t['roots']+t['extra']
    assert t['roots']==r['unique_failed_starts'] and t['acted']==b['acted']
    assert t['selected']==t['replaced']==counts['chosen']
    assert [m['selected'] for m in parts]==b['by_task']
    assert t['steps']==b['second']['steps'] and t['censored']==b['second']['censored']
    assert t['cross_steps']==b['second']['steps_past_block'] and t['original_steps']==b['original']['steps']
    assert t['acted']+t['replaced']==int((at<ticks*W).sum())
    pairs=occupancy(at,ticks,moves,target[moves[:,5]])
    for visits,q in zip(parts,pairs,strict=True):
        assert visits['steps']==q['copy'] and visits['original_steps']==q['source']
        assert visits['selected']==q['count']
    if observed is not None:
        assert observed['ticks']==ticks and observed['seed']==seed
        assert digest(folder/f'opposed-{seed}.pt')==observed['record']
        compare_pairing(combine(pairs),observed,t)
    return dict(seed=seed,visits=parts,pairs=pairs,capacity=counts)


def aggregate(group,n):
    rows=[combine(list(r)) for r in zip(*(z['visits'] for z in group),strict=True)]
    pairs=[combine(list(r)) for r in zip(*(z['pairs'] for z in group),strict=True)]
    budget=gate.combine([z['capacity'] for z in group])
    t=combine(rows)
    summary=combine(pairs)
    assert t['total_steps']==2*n*32*W and t['selected']==budget['chosen']==summary['count']
    assert budget['checks']==2*(4*n-1) and budget['nominal']==budget['checks']*CAP
    return dict(tasks=rows,total=t,occupancy=pairs,common=summary,capacity=budget)


def labels(folder,ranks,n):
    rows=[binary.worker(folder,r,'tree',n,minimum=8,save_age=True) for r in ranks]
    tasks=[binary.total(list(pair)) for pair in zip(*(r['tasks'] for r in rows),strict=True)]
    ages=[binary.total(list(pair)) for pair in zip(*(r['age_parts'] for r in rows),strict=True)]
    periods=[binary.finish(binary.total(list(pair))) for pair in zip(*(r['periods'] for r in rows),strict=True)]
    s=binary.finish(binary.total(tasks))
    for k in ages[0]:
        np.testing.assert_allclose(sum(v[k] for v in ages),s[k],rtol=1.e-10,atol=1.e-7)
    assert len(ages)==len(AGES) and sum(r['used'] for r in rows)==s['roots']
    assert s['split']==sum(z['roots'] for z in ages[1:]) and ages[0]['split']==0
    assert s['split']>=s['opposite']+s['both']
    return dict(tasks=tasks,ages=ages,periods=periods,all=s)


def read(root,method,first,n):
    assert method in ('Sprint','Opposed')
    f=Path(f'Renew{method}S{first}U{n}.json')
    d=json.loads(f.read_bytes())
    assert d['stem']==f.stem and d['ticks']==n*32
    audit(d,'sprint',first,n,CAP)
    origin=None
    if first==76:
        parent=Path(f'Renew{method}S74U4000.json')
        old=json.loads(parent.read_bytes())
        audit(old,'sprint',74,4000,CAP)
        parents(old,d)
        origin=digest(parent)
    folder=root/'target20'/'search'/d['stem']
    marks=d['pairing'] if method=='Opposed' else [None,None]
    group=[unit(folder,r,n,v) for r,v in zip(d['ranks'],marks,strict=True)]
    data=aggregate(group,n)
    m=labels(folder,d['ranks'],n)
    t=data['total']
    assert t['roots']==d['total']['unique_failed_starts'] and t['raw']==d['total']['failed']
    assert m['all']['roots']<=t['acted'] and m['all']['split']<=t['selected']
    assert m['all']['actual_copy']<=t['steps']
    data.update(mature=m,receipt=digest(f),previous=origin,ranks=group)
    if n==4000:
        data['time']=read_log(Path.cwd(),d['stem'],end=d['age'])
        assert data['time']['proof']==data['receipt'] and data['time']['model']==d['model']
    return d,data


def old_check(first,data):
    f=Path(f'sprintLedgerS{first}U4000.json')
    assert digest(f)==HISTORY[first]
    y=json.loads(f.read_bytes())
    assert y['decision']==GATE and y['limit']==CAP and y['receipts']['sprint']==data['receipt']
    assert data['time']==y['time']['sprint']
    t=y['traffic']['groups']['sprint']
    assert data['total']==t['total'] and data['tasks']==t['by_task']
    b=y['binary']['groups']['sprint']
    assert data['mature']==dict(tasks=b['tasks'],periods=b['periods'],all=b['all'],ages=y['selected_ages']['sprint'])
    g=y['gate']['groups']['sprint']['total']
    assert all(g[k]==v for k,v in data['capacity'].items())
    return HISTORY[first]


def run(root,first,n,pin):
    assert config(pin,GATE)['limit']==CAP
    prev,old=read(root,'Sprint',first,n)
    now,arm=read(root,'Opposed',first,n)
    assert all(prev[k]==now[k] for k in ('ticks','bank','sim','fit','limit','center','updates'))
    if first==74:
        assert all(prev[k]==now[k] for k in ('initial','start','first','initial_lr','reference'))
    else:
        assert [z[0] for z in prev['first']]==[z[0] for z in now['first']]
    link=old_check(first,old) if n==4000 else None
    return dict(seed=first,updates=n,gate=GATE,history=link,tasks=TASKS,ages=AGES,margin=350,
                sprint=old,opposed=arm,proof=now['pairing'])


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4])),
                     indent=2,allow_nan=False))

"""Exercise the renderer with the previous control twice, only in memory."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from sprint_note import (FULL,AGES,ARMS,CORE,MULT,ID,BASE,PRIOR,NOISE_BASE,label,choice,read,check_panel,
                         check_stats,design,labels,report,describe)


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise RuntimeError('accepted inconsistent counts or comparison')


def empty():
    return {k:dict(increases=0,decreases=0,net=0,by_bank=[0]*5,by_task=[0]*5)
            for k in ('clean','safety','timeout','by100')}


def point(folder,a,cfg,gate,parents):
    fname=f'renewprice{a}.json'
    raw=read(folder,fname)
    r=deepcopy(raw)
    r['files']={'sprintPrecision76.json':PRIOR}
    r.update(gate=gate,settings=cfg,parents=parents,start=72000,ages=[a])
    r['order']=ks=[label(m,a) for m in ARMS]
    x,y,z=ks
    r['training']={k:r['training'][k] for k in ks[:2]}
    r['totals']={k:r['totals'][k] for k in ks[:2]}
    fake=sha256(('control'+z).encode()).hexdigest()
    r['training'][z]=dict(r['training'][y],sha=fake,gate=gate,fit=cfg['scorer'],limit=cfg['limit'])
    if a>76:
        r['training'][z]['parent']=parents['sprint']
    r['totals'][z]=dict(r['totals'][y],sha=fake)
    for i,row in enumerate(r['records']):
        for key in ('models','logs'):
            row[key]={k:row[key][k] for k in ks[:2]}
        row['models'][z]=dict(row['models'][y],sha=fake,record=sha256((fake+str(i)).encode()).hexdigest())
        row['logs'][z]=deepcopy(row['logs'][y])
    for name in (fname,f'steady{76 if a<=76 else 80}plain{a}.json'):
        r['files'][name]=sha256((folder/name).read_bytes()).hexdigest()
    if a<=76:
        ref=r['pairs']['price_minus_plain'][str(a)]
    else:
        assert r['pairs'][y]['control']==x
        ref={k:r['pairs'][y][k] for k in empty()}
    r['pairs']={CORE:{str(a):ref},'price_plain':{str(a):ref},'sprint_price':{str(a):empty()}}
    check_panel(folder,r,(a,),cfg,gate)
    return r


def stats(pairs):
    items={}
    passed={}
    for x,y,n in FULL:
        key=x+'_'+y
        est=design(n)@np.asarray([pairs[key][str(k)]['clean']['net']/1024 for k in AGES[:n]])
        degenerate=key=='sprint_price'
        flags={}
        for name,v in zip(labels(n),est,strict=True):
            items[key+'_'+name]=dict(pp=v,se=0. if degenerate else .05,simultaneous=None if degenerate else [v-.15,v+.15])
            if not name.isdigit():
                flags[name]=None if degenerate else v>.15
        passed[key]=dict(**flags,accelerating=None if degenerate else all(flags.values()))
    return dict(family=47,seed=7341,draws=5000,critical=3.,items=items,decisions=passed,
                undefined=[k for k,r in items.items() if not r['se']])


def main(folder):
    cfg=choice('new8',16)
    gate='f'*64
    data={}
    parents={}
    for a in AGES:
        if a==77:
            parents={m:data[76]['totals'][label(m,76)]['sha'] for m in ARMS}
        r=point(folder,a,cfg,gate,parents)
        data[a]=r
        # A self-consistent one-win story is still impossible when all
        # twenty-five per-cell 100-step differences are zero.
        bad=deepcopy(r)
        bad['pairs']['sprint_price'][str(a)]['by100'].update(
            net=1,increases=1,by_bank=[1,0,0,0,0],by_task=[1,0,0,0,0])
        reject(check_panel,folder,bad,(a,),cfg,gate)
        bad=deepcopy(r)
        bad['pairs']['sprint_price'][str(a)]['by100'].update(increases=50000,decreases=50000)
        reject(check_panel,folder,bad,(a,),cfg,gate)
        bad=deepcopy(r)
        part=bad['records'][0]['models'][label('sprint',a)]
        part['completed_by']['100'][0]=part['by_task'][0]+1
        reject(check_panel,folder,bad,(a,),cfg,gate)
        t=report(cfg,data,None,None)
        assert f'已测 {a-72}/8 个点' in t and t.count('](sprintPoint')==a-72
        for field in ('net','by_bank','by_task','increases'):
            bad=deepcopy(r)
            p=bad['pairs'][CORE][str(a)]['clean']
            if field.startswith('by_'):
                p[field][0]-=1
                p[field][1]+=1
            else:
                p[field]+=1
            reject(check_panel,folder,bad,(a,),cfg,gate)
        bad=deepcopy(r)
        bad['records'][0]['logs'][label('sprint',a)]['gpu']=1
        reject(check_panel,folder,bad,(a,),cfg,gate)
    pairs={key:{str(a):t['pairs'][key][str(a)] for a,t in data.items()} for key in data[73]['pairs']}
    for m in ('duration','head'):
        pairs[m+'_plain']={str(a):read(folder,f'renew{m}{a}.json')['pairs'][m+'_minus_plain'][str(a)] for a in AGES[:4]}
    s=stats(pairs)
    check_stats(s,pairs)
    bad=deepcopy(s)
    bad['items'][CORE+'_slope']['pp']+=.0001
    reject(check_stats,bad,pairs)
    bad=deepcopy(s)
    bad['decisions'][CORE]['accelerating']=True
    reject(check_stats,bad,pairs)
    assert MULT==.6 and '退化' in describe(s['decisions']['sprint_price'])
    old=read(folder,'doseResult76.json',NOISE_BASE)
    scale={'totals':{ID:old['totals'][BASE[0]]},'comparison':{k:old['totals'][k] for k in BASE},
           'stats':{'rows':{m:dict(counts=empty(),pp=0.,joint=None) for m in ('plain','price')}}}
    for noise in (None,scale):
        t=report(cfg,data,dict(stats=s),noise)
        assert '47 项' in t and '已测' not in t and ('六成推理' in t)==bool(noise)
    print('8 control panels, 66 corruptions, degenerate cases and two report formats passed')


if __name__=='__main__':
    main(Path(sys.argv[1]))

"""Exercise the paired report, rejection cases and family-level interval calculation."""
import copy
import json
import io
import contextlib
import tempfile
from pathlib import Path

import numpy as np
from bridge_stats import summary,diff
from bridge_cross import SEED,CODES,analyze,AGES
from bridge_note import check,report,ARMS,CARDS


def fixture(slots,base,results):
    v='ffhb'
    a=115
    rows=[dict(code=code,success=40920,new=j,actions=4000,level=.5-.02*j)
          for j,code in enumerate([f'p{i}' for i in range(6)]+['new','old'])]
    rows[1]['success']=rows[2]['success']=40927
    rows[7].update(success=40930,new=0,level=1.)
    d=dict(name=v+str(a),stats=dict(items={},family=18),draws=5000,records={},reach={},
           rows=rows,winner=1,including_endpoints='old',level=.48,grid='g',lock='l',
           old='o',model='m',risk='r',rates=[.005,.02,.1,.35,.7,.95],cards=CARDS[:2])
    for part,s in [('confirm',slice(2)),('test',slice(None))]:
        cards=CARDS[:2] if part=='confirm' else CARDS[2:]
        d['records'][part]={}
        k=d[part]=dict(trials=base[s].size,distinct=sum(len(np.unique(x)) for x in slots[s]),groups={},paired={})
        data={c:results[a,v,c][s] for c in CODES}
        data['old']=base[s]
        for c,y in data.items():
            row=k['groups'][c]=summary(y)
            d['records'][part][c]=[dict(spec=dict(card=t,factor=.4,code=c,lock='l',new='m',
                                           risk='r',old='o',level=.48),counts=b,new=4,actions=13,used=3)
                                    for t,b in zip(cards,row['by_bank'],strict=True)]
        for p in ('high_new','new_old','high_old'):
            i,j=p.split('_')
            r=k['paired'][p]=diff(data[j],data[i])
            d['stats']['items'][part+'_'+p+'_success']=dict(pp=r['net']*100/base[s].size,joint=[-.2,.2])
        d['reach'][part]=dict(old_fail_flagged=0,old_fail_unflagged=int((base[s]!=0).sum()),
                  route_used=3*len(cards),old_flagged=0,route_saved_no_switch=0,route_lost_no_switch=1)
    check(d,v,a)
    for change in [lambda x:x.update(winner=2),lambda x:x.update(grid=None,level=0.),
                   lambda x:x['records']['test']['old'][1]['spec'].update(card='j1'),
                   lambda x:x['records']['confirm']['new'][0]['spec'].update(lock='bad'),
                   lambda x:x['records']['confirm']['high'][0]['spec'].update(level=.7),
                   lambda x:x['test']['paired']['high_new'].update(net=123456),
                   lambda x:x['confirm']['paired']['high_old']['matrix'][0].__setitem__(0,0),
                   lambda x:x['records']['test']['high'][0]['spec'].update(factor=1.),
                   lambda x:x['reach']['test'].update(old_fail_unflagged=-1)]:
        z=copy.deepcopy(d)
        change(z)
        try:check(z,v,a)
        except AssertionError:pass
        else:raise RuntimeError('bad record accepted')
    with tempfile.TemporaryDirectory() as p:
        for key in ARMS:
            d['name']=key+str(a)
            (Path(p)/('bridge'+d['name']+'.json')).write_text(json.dumps(d))
        f=io.StringIO()
        with contextlib.redirect_stdout(f):report(Path(p),a)
        assert f.getvalue().count('按步路由')>=6 and '18 项' in f.getvalue()


def verify():
    rng=np.random.default_rng(344)
    slots=np.stack([np.stack([1600*t+np.arange(4096)%(1501+(t==0)) for t in range(5)]) for _ in range(5)])
    rand=lambda:rng.choice(3,size=slots.shape,p=[.99,.007,.003])
    base=rand()
    results={(a,v,c):rand() for a in AGES for v in ARMS for c in CODES}
    results[114,'fcha','high']=base.copy()
    fixture(slots,base,results)
    result=analyze(slots,base,results,100)
    assert result['stats']['family']==71 and result['old_fail']==int((base!=0).sum())
    assert result['stats']['items']['114_fcha_high_old']['joint'] is None
    y=results[120,'ffhb','high']
    x=results[115,'ffhb','high']
    gains=((y==0)&(x!=0)).sum()
    losses=((x==0)&(y!=0)).sum()
    assert result['paired']['change_ffhb_high']['net']==gains-losses
    # Directly gather per-slot net and size, without multiplying by a vector of multiplicities.
    g=np.random.default_rng(SEED)
    sim=np.zeros(100)
    for bank,key in enumerate(slots):
        for task,k in enumerate(key):
            ids,ix,n=np.unique(k,return_inverse=True,return_counts=True)
            draw=g.integers(0,len(n),size=(100,len(n)))
            def counts(m):return np.bincount(ix,weights=m[bank,task]==0)[draw].sum(1)
            sim+=4*(counts(y)-counts(x))/n[draw].sum(1)
    stat=result['stats']['items']['change_ffhb_high']
    assert abs(stat['pp']-(gains-losses)/1024)<1e-10
    assert abs(stat['se']-np.std(sim,ddof=1))<1e-10
    print('JOINT_71_OK',gains,losses,stat['se'])


if __name__=='__main__':verify()

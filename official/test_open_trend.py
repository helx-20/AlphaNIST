"""Hand calculations, entropy forks and common random draw tests."""
import numpy as np
from open_trend import ARMS,N,family,identity,window


def main():
    for m in ARMS:
        assert identity(m,54)==('officialFive','official',None)
    for a in (54,55,56,57,58):
        assert window(a)==list(range(max(a-3,54),a+1))
    for m in ('plain','tree'):
        assert identity(m,58)==('catalog58','flow'+m+'58',54)
        assert identity(m,59)==('grow59','grow'+m+'59',58)
        assert identity(m,65)==('long69more'+m+'65','more'+m+'65',64)
        assert identity(m,69)==('reach73'+m+'69','r73'+m+'69',68)
        assert identity(m,72)==('reach73'+m+'72','r73'+m+'72',68)
        assert identity(m,73)==('steady76'+m+'73','s76'+m+'73',72)
        assert identity(m,77)==('steady80'+m+'77','s80'+m+'77',76)
    assert identity('official',59)==('catalog59','adaptive59',54)
    assert identity('official',60)==('long69span60','span60',59)
    assert identity('official',69)==('long69span69','span69',59)
    assert identity('official',70)==('stride73ppo70','a73ppo70',69)
    assert identity('official',74)==('stride77ppo74','a77ppo74',73)
    rows=[dict(age=54000,success=100000,safety=2300,timeout=100,by_task=[20000]*5)]
    ix={}
    for i,m in enumerate(ARMS):
        ix[m]={54:0}
        for a in range(55,62+i):
            ix[m][a]=len(rows)
            gain=(a-54)*(i+1)
            rows.append(dict(age=1000*a,success=100000+gain,safety=2300-gain,timeout=100,
                             by_task=[20000+gain]+[20000]*4))
    obs=np.array([v['success'] for v in rows])/1024
    sim=obs+np.arange(100)[:,None]/1024
    d=family(rows,ix,sim)
    assert d['radius']==0 and len(d['series']['tree'])==10
    c=d['contrasts']
    assert c['plain-official.55.mean']['net']==1 and c['plain-official.55.mean']['n']==2
    assert c['plain-official.55.mean']['pp']==1/2048
    assert c['tree-plain.62.level']['net']==8 and 'tree-plain.63.level' not in c
    assert c['tree.61.blocks']['net']==48 and c['tree.61.blocks']['pp']==12/1024
    assert c['tree.61.blocks']['task']==[48,0,0,0,0]
    assert c['tree.61.four']['net']==12 and 'tree.60.blocks' not in c
    assert c['plain.61.blocks']['safety']==-32 and c['plain.61.four']['timeout']==0
    assert d['peaks']['count']==10+15+21 and d['peaks']['radius']==0
    changes=d['changes']
    assert changes['count']==8 and changes['radius']==0
    change=changes['table']
    assert change['plain-official.61.level']['net']==4
    assert change['plain-official.61.mean']['net']==16
    assert change['plain-official.61.level']['pp']==change['plain-official.61.mean']['pp']==4/1024
    assert change['tree-official.61.mean']['pp']==8/1024
    assert change['tree-plain.62.mean']['task']==[16,0,0,0,0]
    assert 'tree-plain.63.mean' not in change and 'tree-plain.60.mean' not in change
    # A paired perturbation shared by two policies cancels in their gap but not against the third.
    t=sim.copy()
    for m in ('plain','tree'):
        t[:50,ix[m][61]]+=8/1024
    v=family(rows,ix,t)['changes']
    assert v['radius']==8/1024
    assert v['table']['tree-plain.61.level']['single']==[4/1024]*2
    assert v['table']['plain-official.61.mean']['single']==[4/1024,6/1024]
    x=d['peaks']['arms']['tree']['comparisons']
    assert x['previous']['overlap']==3 and x['previous']['net']==12
    assert x['distinct']==x['adjacent'] and x['distinct']['net']==48
    samples=sim.copy()
    for m in ARMS:
        for j in list(ix[m].values())[1:]:
            samples[:,j]=samples[:,0]
    plateau=family([dict(rows[0],age=r['age']) for r in rows],ix,samples)
    for z in plateau['peaks']['arms'].values():
        for q in ('previous','distinct'):
            assert z['comparisons'][q]['end']==57000 and z['comparisons'][q]['net']==0
    early=plateau['series']
    test=early['tree']
    # Two previous tied best windows, both strictly prior to the latest four.
    for i in (4,5):
        test[i]=dict(test[i],sum_success=test[i]['sum_success']+23,mean=test[i]['mean']+23/4096)
    from open_trend import peaks
    ref=peaks(early,ix,samples)['arms']['tree']['comparisons']
    assert ref['previous']==ref['distinct'] and ref['distinct']['end']==58000
    assert ref['distinct']['net']==-23 and ref['adjacent']['net']==-23
    sim[:20,-1]+=3/1024
    assert family(rows,ix,sim)['radius']==3/1024
    print('open trajectory boundaries and paired means passed')


if __name__=='__main__':
    main()

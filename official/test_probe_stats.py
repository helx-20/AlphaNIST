"""Independent enumeration of contrasts and direct same-slot resampling."""
import numpy as np
from probe_stats import ORDER,PRIMARY,AGES,RESULTS,contrast,intervals,analyze


def fails(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('accepted corrupt test input')


def explicit(z):
    vals={}
    for area in ('overall','rj45'):
        for left,right in (('sprint','plain'),('price','plain'),('sprint','price')):
            def gap(mode,age):
                v=z[:,ORDER.index((mode,left,age))]-z[:,ORDER.index((mode,right,age))]
                return v[4] if area=='rj45' else sum(v)/5
            nat=np.array([gap('native',a) for a in AGES])
            alt=np.array([gap('scaled',a) for a in AGES])
            for setting,w in (('scaled',alt),('native',nat),('interaction',alt-nat)):
                name=f'{area}_{left}_{right}_{setting}_'
                vals.update({name+str(a):v for a,v in zip(AGES,w,strict=True)})
                vals[name+'mean']=w.mean()
                vals[name+'first7']=sum(w[:7])/7.
                vals[name+'shift']=np.mean(w[4:])-np.mean(w[:4])
                vals[name+'slope']=sum((i-3.5)*v for i,v in enumerate(w))/42.
    return vals


def check():
    assert len(PRIMARY)==4 and len(ORDER)==48
    x=np.zeros((5,len(ORDER)))
    x[4,ORDER.index(('scaled','sprint',80))]=100
    p=contrast(x)
    assert all(p[k]==0 for k in PRIMARY)
    assert p['rj45_sprint_plain_interaction_mean']==12.5
    assert p['overall_sprint_plain_scaled_shift']==5
    x[4,ORDER.index(('native','sprint',73))]=21
    p=contrast(x)
    assert p['rj45_sprint_plain_interaction_first7']==-3.
    zeros=intervals(p,{k:np.repeat(v,100) for k,v in p.items()},PRIMARY)
    assert zeros['critical'] is None and all(v['direction']=='undefined' for v in zeros['items'].values())
    rng=np.random.default_rng(19)
    slots=np.broadcast_to(np.array([9,1,7,7,2,1,7,9,7,7]),(5,5,10))
    y=rng.integers(0,3,slots.shape+(48,))
    d={k:{name:y[...,i]==j for j,name in enumerate(RESULTS)} for i,k in reversed(list(enumerate(ORDER)))}
    a=analyze(d,slots,100)
    assert a['primary']['family']==4 and a['supplement']['family']==216
    expected=explicit((y==0).mean((0,2))*100)
    r=np.random.default_rng(7341)
    values=np.zeros((100,5,48))
    for b,t in np.ndindex(5,5):
        ids=np.unique(slots[b,t])
        for i,sample in enumerate(r.choice(ids,size=(100,4))):
            tests=np.concatenate([y[b,t,slots[b,t]==idx] for idx in sample])
            values[i,t]+=(tests==0).mean(0)*20.
    boots=[explicit(row) for row in values]
    for block in ('primary','supplement'):
        items=a[block]['items']
        assert set(items)==set(PRIMARY if block=='primary' else expected)
        zs=[]
        for k,item in items.items():
            v=np.array([row[k] for row in boots])
            e=v.std(ddof=1)
            np.testing.assert_allclose([item['pp'],item['se']],[expected[k],e],rtol=0,atol=1e-11)
            zs.append(np.abs(v-expected[k])/e)
        critical=np.percentile(np.max(zs,0),95.)
        np.testing.assert_allclose(a[block]['critical'],critical,rtol=0,atol=1e-11)
        for k,v in items.items():
            np.testing.assert_allclose(v['joint'],v['pp']+np.array([-1,1])*critical*v['se'],atol=1e-11)
    fails(lambda:analyze({k:v for k,v in d.items() if k!=ORDER[0]},slots,100))
    d[ORDER[-1]]['timeout']=d[ORDER[-1]]['clean']
    fails(lambda:analyze(d,slots,100))
    print('PROBE_STATS_OK',a['primary']['critical'],a['supplement']['critical'])


if __name__=='__main__':
    check()

"""Check definitions independently for all 12 contrasts and the interaction."""
import numpy as np
from aim_panel import originals,AGES,REF,NEW,ARMS,origin,label
from aim_effects import METHODS,ORDER,EFFECTS,NAMES,RESULTS,analyze,decide,contrast
from aim_full import native_points


def test():
    assert ARMS==METHODS
    ids=('P','E','G','I','J','K','L')
    for name in ARMS:
        for age in AGES:
            assert label(name,age)
    assert len(set(label(m,a) for m in ARMS for a in AGES))==56
    rng=np.random.default_rng(190751)
    x=rng.uniform(0.,100.,(3,7,8))
    d=dict(zip(ids,x.transpose(1,0,2)))
    result=contrast(x.reshape(3,-1))
    for term in EFFECTS:
        if term=='interaction':
            y=d['J']-d['L']-d['I']+d['K']
        else:
            i,j=term.split('_')
            y=d[i]-d[j]
        for j,k in enumerate(AGES):
            np.testing.assert_allclose(y[:,j],result[f'{term}_{k}'])
        np.testing.assert_allclose(result[term+'_mean'],y.mean(1))
        np.testing.assert_allclose(result[term+'_slope'],np.polyfit(AGES,y.T,1)[0])
        np.testing.assert_allclose(result[term+'_shift'],y[:,4:].mean(1)-y[:,:4].mean(1))
    slots=rng.integers(43,size=(5,5,127))
    outcomes={}
    for k in ORDER:
        z=rng.integers(3,size=slots.shape)
        outcomes[k]={key:(z==i) for i,key in enumerate(RESULTS)}
    r=analyze(outcomes,slots,None,300)
    assert r['family']==132 and set(r['items'])==set(NAMES)
    assert all(abs(v['pp'])<100 for v in r['items'].values())
    z=outcomes[ORDER[0]]
    none=analyze(dict.fromkeys(ORDER,z),slots,None,200)
    assert none['critical'] is None
    assert all(v['accelerating'] is None for v in none['decisions'].values())
    assert none['gains']==dict(J=None,L=None)
    net=np.stack([outcomes[z]['clean'].mean()*100 for z in ORDER]).reshape(7,8)
    controls={}
    for i,j,key in [(1,0,'E_P'),(2,0,'G_P'),(2,1,'G_E')]:
        y=net[i]-net[j]
        for k,v in zip((*AGES,'mean','slope','shift'),[*y,y.mean(),np.polyfit(AGES,y,1)[0],y[4:].mean()-y[:4].mean()],strict=True):
            controls[key+'_'+str(k)]={'pp':float(v)}
    analyze(outcomes,slots,{'items':controls},100)
    controls['G_E_mean']['pp']+=.01
    try:
        analyze(outcomes,slots,{'items':controls},100)
    except AssertionError:
        pass
    else:
        raise AssertionError('bad control check')
    print('PASS control contrasts, 56 outcomes, 132 contrasts, null family')


if __name__=='__main__':
    test()

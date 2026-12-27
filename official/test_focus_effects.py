"""Check definitions independently for all 12 contrasts and the two interactions."""
import numpy as np
from focus_panel import originals,AGES,REF,NEW,ARMS,origin,label
from focus_effects import METHODS,ORDER,EFFECTS,NAMES,RESULTS,analyze,decide,contrast
from focus_full import native_points


def test():
    assert ARMS==METHODS
    ids=('A','P','C','E','F','G','H')
    source=originals()
    for name in REF:
        for age in AGES:
            assert label(name,age) in source['totals']
    rng=np.random.default_rng(190751)
    x=rng.uniform(0.,100.,(3,7,8))
    d=dict(zip(ids,x.transpose(1,0,2)))
    result=contrast(x.reshape(3,-1))
    for term in EFFECTS:
        if term=='linear_interaction':
            y=d['G']-d['H']-d['E']+d['A']
        elif term=='pair_interaction':
            y=d['F']-d['C']-d['E']+d['A']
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
    print('PASS baseline records, 56 outcomes, 132 contrasts, null family')


if __name__=='__main__':
    test()

import json
from method_pairs import ROOT,SECTIONS,WAVES,formula,render,report
from state_risk import digest


if __name__=='__main__':
    all_w=set(WAVES.values())
    full,spec=formula(all_w)
    assert 11 not in full and set(full)<=all_w
    assert spec['weaklong__bandlong']==dict(weaklong=1,bandlong=-1)
    assert spec['weaklong__softtime']==dict(weaklong=1,softtime=-1)
    assert spec['pulse__broad']==dict(pulse=1,broad=-1)
    assert spec['sparse__narrow']==dict(sparse=1,narrow=-1)
    assert len(spec)==sum(len(group) for group in SECTIONS.values())
    assert all(set(v.values())=={1,-1} and sum(v.values())==0 for v in spec.values())
    assert spec['nested__bandtotal__bytask__ordinary']==dict(nested=1,bandtotal=-1,bytask=-1,ordinary=1)
    assert spec['halftask__bandtotal__tasklight__ordinary']==dict(halftask=1,bandtotal=-1,tasklight=-1,ordinary=1)
    assert spec['latetask__latehazard__bytask__ordinary']==dict(latetask=1,latehazard=-1,bytask=-1,ordinary=1)
    for w in all_w-{9}:
        waves,reduced=formula(all_w-{w})
        assert w not in waves
        assert all(all(WAVES[m]!=w for m in terms) for terms in reduced.values())
    d=json.loads((ROOT/'methodPairs53.json').read_bytes())
    assert render(d)==(ROOT/'METHODS_CN.md').read_text()
    current,labels=formula({w for w in all_w if report(w).exists()})
    assert set(d['comparisons'])==set(labels)
    assert d['reports']=={str(w):digest(report(w)) for w in current}
    tables={w:json.loads(report(w).read_bytes()) for w in current}
    for key,r in d['comparisons'].items():
        terms=labels[key]
        assert r['coefficients']==terms
        for task in range(5):
            assert sum(k*tables[WAVES[m]]['totals'][m]['by_task'][task] for m,k in terms.items())==r['by_task'][task]
        assert sum(r['by_task'])==r['net']==sum(r['by_bank'])
        assert abs(r['net']/1024-r['macro']['pp'])<1e-10
        if len(terms)==2:
            assert r['net']==r['won']-r['lost']
    print('METHOD_PAIRS_OK')

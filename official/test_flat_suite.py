"""Check signed effects and simultaneous bands against the exact common-slot resamples."""
import numpy as np

from flat_suite import assess,joint,BASE,END,formulas,check_slots


def test():
    shape=(5,5,64)
    ids=np.tile(np.arange(64)//3,(5,5,1))
    rng=np.random.default_rng(4)
    new=tuple(m+'65' for m in END)
    names=(*BASE,*new)
    values={n:rng.integers(0,2,size=shape).astype(bool) for n in names}
    a,b,c,u,p,t=names
    inp=[v.copy() for v in values.values()]
    data=assess(values,ids,new,200)
    band=joint(values,ids,new,data,200)
    assert all(np.array_equal(x,y) for x,y in zip(values.values(),inp,strict=True))
    # Resample actual lanes via cluster multiplicities. The four-model interaction
    # may exceed one on an individual lane even though each input is binary.
    delta=values[p].astype(int)-values[u]-values[b]+values[a]
    assert np.max(np.abs(delta))==2
    assert data['change_plain']['net']==int(delta.sum())
    expected=np.zeros((200,6))
    rng=np.random.default_rng(7341)
    x=np.stack(inp,axis=-1)
    for bank in range(5):
        for task in range(5):
            for i in range(0,200,100):
                z=rng.integers(0,22,size=(100,22))
                n=np.stack([np.bincount(v,minlength=22) for v in z])[:,ids[bank,task]]
                expected[i:i+100]+=4*(n@x[bank,task])/n.sum(1)[:,None]
    matches={}
    for key,terms in formulas(new).items():
        q=matches[key]=sum(expected[:,names.index(m)]*w for m,w in terms.items())
        assert data[key]['net']==sum(int(values[m].sum())*w for m,w in terms.items())
        np.testing.assert_allclose(data[key]['macro']['interval'],np.percentile(q,[2.5,97.5]),atol=1.e-12)
    error=[np.abs(matches[m]-data[m]['macro']['pp']) for m in ('plain','tree')]
    radius=np.percentile(np.maximum(*error),95)
    np.testing.assert_allclose(radius,band['radius'],atol=1.e-12)
    for name in ('plain','tree'):
        center=data[name]['macro']['pp']
        np.testing.assert_allclose(band['intervals'][name],[center-radius,center+radius],atol=1.e-12)
    all_equal={m:values[a] for m in names}
    null=assess(all_equal,ids,new,100)
    assert joint(all_equal,ids,new,null,100)['radius']==0
    assert all(v['net']==0 and v['macro']['interval']==[0.,0.] for v in null.values())
    try:
        check_slots(np.ones((5,5,4096),dtype=np.int64))
    except AssertionError:
        return
    raise AssertionError('accepted a different initial-state table')


if __name__=='__main__':
    test()
    print('FLAT_SUITE_OK')

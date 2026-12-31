"""Check all preregistered contrasts, resampling and label boundaries on CPU."""
from copy import deepcopy
import numpy as np
import pick_end_compare as e


def reject(fn,*args):
    try:fn(*args)
    except (AssertionError,KeyError,ValueError):return
    raise AssertionError('accepted malformed input')


def main():
    for a in (85,87,89,90,93,91.):
        reject(e.last.origin,a)
    for name in ('p90mixed92','p92wpick90','p92mixed93','p92plain91','p92wpick92extra','p92wpick91\n'):
        reject(e.native.parse,name)
    for m in ('mixed','wpick'):
        for a in (91,92):
            label=e.native.key(90,m,a)
            assert e.native.parse(label)==(90,m,a)
            assert e.last.label(m,a)==label
    x=np.random.default_rng(620).normal(size=(100,32))
    out=e.contrast(x)
    assert len(out)==37
    for i,t in enumerate('RPA',1):
        d=x[:,:8]-x[:,8*i:8*i+8]
        for j in range(8):
            np.testing.assert_array_equal(out[f'W_{t}_{j+85}'],d[:,j])
        for k,v in [('early',d[:,:4].mean(1)),('late',d[:,4:].mean(1)),('mean',d.mean(1)),
                    ('change',(d[:,4:]-d[:,:4]).mean(1))]:
            np.testing.assert_allclose(out[f'W_{t}_{k}'],v,atol=1e-13)
    np.testing.assert_allclose(out['W_change'],(x[:,4:8]-x[:,:4]).mean(1),atol=1e-13)
    out=e.secondary(x[:,:8])
    assert len(out)==10
    for i,t in enumerate('WRPA'):
        np.testing.assert_array_equal(out[t+'_switch'],x[:,i+4]-x[:,i])
        if i:
            np.testing.assert_array_equal(out['W_'+t+'_six'],x[:,4]-x[:,4+i])
            np.testing.assert_allclose(out['W_'+t+'_change'],out['W_switch']-out[t+'_switch'],atol=1e-13)
    slots=np.broadcast_to(np.array([0,0,1,2,3,3,3,3]),(5,5,8))
    rng=np.random.default_rng(102)
    y=rng.integers(0,3,(*slots.shape,32))
    assert e.analyze(y,slots,100)['family']==37 and e.reduced(y[...,:8],slots,100)['family']==10
    check=e.draw_by_task(y==0,slots,100)
    direct=np.zeros_like(check)
    g=np.random.default_rng(e.SEED)
    for bank in range(5):
        for task in range(5):
            for j,chosen in enumerate(g.integers(0,4,(100,4))):
                idx=np.concatenate([np.where(slots[bank,task]==k)[0] for k in chosen])
                direct[task,j]+=20*(y[bank,task,idx]==0).mean(0)
    np.testing.assert_allclose(check,direct,atol=1.e-12)
    reject(e.analyze,y[...,:16],slots,100)
    reject(e.reduced,y[...,7:],slots,100)
    a={}
    for c in 'WRPA':
        for k in e.AGES:
            first=84+((k-85)//(2 if c in 'WR' else 4))*(2 if c in 'WR' else 4)
            z=dict(age=k*1000,parent=e.START if first==84 else str(first),sha=str(k),code=first,
                   entropy_on=1000*(k-first),entropy_off=0)
            for col in ('age','parent','entropy_off','entropy_on'):
                reject(e.check,dict(z,**{col:-1}),c,k,deepcopy(a))
            e.check(z,c,k,a)
    print('37 + 10 contrasts, 2,500 cluster redraws and 128 parent, age and entropy faults passed')


if __name__=='__main__':
    main()

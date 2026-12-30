"""Check paired resampling and all old comparison sources before the new continuation."""
from pathlib import Path
import json,sys
import numpy as np
from pick_long_panel import native,at,origin,ARMS,AGES,CODES,PINS,digest,BANKS,TASKS
from pick_long_compare import contrast,draw_by_task,analyze,SEED


def rejects(fn,*args):
    try:
        fn(*args)
    except (AssertionError,ValueError):
        return
    raise ValueError('accepted invalid input')


def test():
    rng=np.random.default_rng(42444)
    for a in AGES:
        k=origin(a)
        path=native.HERE/(('clock' if a<=88 else 'seven')+f'Point{a}.json')
        assert digest(path)==PINS[a]
        doc=json.loads(path.read_bytes())
        for m in ARMS:
            name,api=at(a,m)
            assert [api.device(name,s) for s in BANKS]==[0,0,1,0,1]
            if m in native.ARMS:
                assert native.parse(name)==(k,m,a)
                for wrong in (name[:-2]+str(k),name[:-2]+str(k+3),name+'0',name.replace(m,'formed')):
                    rejects(native.parse,wrong)
            else:
                assert [r['logs'][name]['gpu'] for r in doc['records']]==[0,0,1,0,1]
                assert doc['training'][name]['entropy_off']==0
    for a in (86,91,100,87.,'87'):
        rejects(origin,a)
    z=rng.uniform(size=(100,4,4))
    out=contrast(z.reshape(100,16))
    assert len(out)==25
    for i in (1,2,3):
        d=z[:,0]-z[:,i]
        prefix='W_'+CODES[i]+'_'
        for t,a in enumerate(AGES):
            np.testing.assert_array_equal(out[prefix+str(a)],d[:,t])
        for key,weights in (('early',[.5,.5,0,0]),('late',[0,0,.5,.5]),('mean',[.25]*4),
                            ('change',[-.5,-.5,.5,.5])):
            np.testing.assert_allclose(out[prefix+key],d@weights,atol=1.e-14)
    np.testing.assert_allclose(out['W_change'],z[:,0]@[-.5,-.5,.5,.5],atol=1.e-14)
    slots=np.tile([0,2,1,7,1,2,1,4,4,2,0],(5,5,1))
    y=rng.integers(0,3,size=(*slots.shape,16))
    actual=draw_by_task(y==0,slots,100)
    rng=np.random.default_rng(SEED)
    direct=np.zeros_like(actual)
    for i in range(5):
        for j in range(5):
            keys=np.unique(slots[i,j])
            for b in range(100):
                chosen=rng.choice(keys,size=len(keys),replace=True)
                sample=np.concatenate([y[i,j,slots[i,j]==key] for key in chosen])
                direct[j,b]+=(sample==0).mean(0)*20.
    np.testing.assert_allclose(direct,actual,atol=1.e-13)
    zeros=analyze(np.zeros_like(y),slots,100)
    assert not any(zeros['success_gate'].values()) and zeros['critical'] is None
    assert all(x['joint'] is None for x in zeros['items'].values())
    ans=analyze(y,slots,100)
    assert ans['draws']==100 and ans['family']==25 and ans['critical']>1
    print('All 25 terms, 40 new jobs, 40 reference jobs, 100 direct repeated-slot draws and fixed columns OK')


def verify_old(root):
    previous={}
    for a in AGES:
        path=native.HERE/(('clock' if a<=88 else 'seven')+f'Point{a}.json')
        doc=json.loads(path.read_bytes())
        for m in ARMS[2:]:
            name,api=at(a,m)
            model,meta=api.source(root,name)
            assert meta==doc['training'][name] and digest(model)==meta['sha']
            assert meta['age']==1000*a and meta['entropy_off']==0
            for col in ('first','initial','pilot','parent','receipt','dataset','copies','code'):
                assert meta.get(col)==previous.setdefault((m,origin(a),col),meta.get(col))
            if a==88:
                previous[m,'end']=meta['sha']
            if a>=89:
                assert meta['parent']==previous[m,'end']
            print(name,meta['sha'][:10])


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        verify_old(Path(sys.argv[1]))

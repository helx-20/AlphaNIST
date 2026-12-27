"""Bind both stages to the full simulation report and recover its held-out totals."""
import numpy as np
from hermite_runtime import records,SECOND,THIRD,PILOT,FIRST,CODE,POLICY
from hermite_io import source,sealed,load,save,touch
from hermite_stats import old,inference


def summarize(work,out,pilot):
    code=touch(out)
    mode='pilot' if pilot else 'formal'
    filename=work/('fv94'+mode+'.json')
    binding,full=records(work,mode)
    ref=load(filename,binding)
    sig,train=source(out,pilot,full)
    lock,report,net=sealed(out,pilot,sig)
    assert report['policy']==POLICY and report['version']==CODE
    schedule=range(PILOT,PILOT+4) if pilot else range(SECOND,THIRD+96)
    assert len(list(out.glob('check-*.json')))==len(schedule)
    for m in report['preparation']+report['calibration']:
        k=m['index'],m['rank']
        r=train[k]['rows']['reference']
        assert m['sha']==r['sha'] and m['rows']==r['rows'] and m['paths']==r['paths']
    all_rows=[]
    checks=[]
    for i in schedule:
        data=load(out/f'check-{i}.json')
        assert (data['index'],data['reference'],data['lock'])==(i,binding,lock)
        assert len(data['cards'])==2
        batch=[]
        for j,t in enumerate(data['cards']):
            r=full[i,j]
            if not pilot:
                assert (i,j) not in train
            for k,n in [('base','reference'),('forks','pairs')]:
                m=t[k]
                assert (m['index'],m['rank'])==(i,j)
                assert (m['sha'],m['rows'],m['paths'])==tuple(r['rows'][n][s] for s in ('sha','rows','paths'))
                assert 0.<=m['replay']<.001
            x=np.array(t['measurement'])
            assert x[0]==r['reference'] and x[2]==r['new'] and x.shape==(38,)
            assert (x[3:6]>=0.).all() and (x[6:].reshape(4,2,4)[:,:,2:]>=0.).all()
            np.testing.assert_array_equal(x[3:6]*2,np.rint(x[3:6]*2))
            checks.append([i,j,t['base']['replay'],t['forks']['replay']])
            batch.append(x)
        z=np.sum(batch,axis=0)
        prev=np.asarray(ref['measure'][i-(PILOT if pilot else FIRST)])
        np.testing.assert_allclose(old(z),prev,rtol=1.e-11,atol=1.e-8)
        all_rows.append(z)
    x=np.stack(all_rows)
    prep=report['preparation']
    calib=report['calibration']
    max_error=max([max(i[2:]) for i in checks]+[m['replay'] for m in prep+calib])
    max_proj=max(m['projection'] for m in prep)
    assert len({r['rng'] for r in full.values()})==len(full)
    stats=None if pilot else inference(x.reshape(2,96,-1),report['alpha'])
    # The short pilot deliberately reuses records to test every code path, never to estimate effects.
    result=dict(version=code,mode=mode,policy=POLICY,reference=binding,count=len(x),
                lock=lock,locked=report,checks=checks,max_replay=max_error,max_projection=max_proj,
                held_out=None if pilot else [SECOND,THIRD+96],measure=None if pilot else x.tolist(),stats=stats)
    output=work/('hermite95'+mode+'.json')
    print('REPORT',save(output,result),len(x),max_error,max_proj,flush=True)
    if stats:
        print('ALPHA',stats['alpha'],'CRITICAL',stats['critical'],flush=True)
        for k,items in stats['scales'].items():
            for n,v in items.items():
                print(k,n,*[round(v[s],7) for s in ('value','lower','upper')])

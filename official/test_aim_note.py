"""Independent table arithmetic, failure modes, and chart smoke test on synthetic trials."""
from pathlib import Path
import io,json,contextlib,tempfile
from unittest.mock import patch
import numpy as np
import aim_note as f
from aim_chart import render as chart
from aim_effects import analyze


def fixture():
    rng=np.random.default_rng(93474)
    slots=rng.integers(64,size=(5,5,4096))
    vals={}
    for m,t in f.ORDER:
        p=.989+.0015*rng.standard_normal()
        if m in ('focusmean',):
            p=.72+.015*rng.standard_normal()
        y=rng.random(slots.shape)
        r=(y>=p).astype(int)+(y>=.5*(1+p))
        vals[m,t]={k:r==i for i,k in enumerate(f.RESULTS)}
    return analyze(vals,slots,None,5000)


def reject(x,fn):
    z=json.loads(json.dumps(x))
    fn(z)
    try:
        f.check(z)
    except AssertionError:
        return
    raise ValueError('invalid summary accepted')


def test():
    stats=json.loads(json.dumps(fixture()))
    c=f.check(stats)
    a=f.averaged(c)
    idx=lambda k:f.IDS.index(k)
    d=c[:,:,idx('J')]-c[:,:,idx('I')]-c[:,:,idx('L')]+c[:,:,idx('K')]
    np.testing.assert_array_equal(d.mean(2),a[11])
    reject(stats,lambda z:z['items']['J_I_mean'].update(pp=500))
    reject(stats,lambda z:z['items']['interaction_shift'].update(joint=[-1.,800.]))
    reject(stats,lambda z:z['gains'].update(L=not stats['gains']['L']))
    reject(stats,lambda z:z.update(seed=0))
    reject(stats,lambda z:z['decisions']['L_P'].update(average=None))
    reject(stats,lambda z:z['counts'][0][0].__setitem__(0,-1))
    reject(stats,lambda z:z['order'].reverse())
    q=f.read(Path(__file__).resolve().parent/'focusMotion73.json')
    q['rows']=dict(zip(f.METHODS,q['rows'].values(),strict=True))
    for row in q['rows'].values():
        a=row['metrics'][0]['all8']
        e=a['motion']**2
        part=a['cosine']**2
        row['axis']=[dict(motion2=e,parallel2=(1+part)*.5*e,orthogonal2=(1-part)*.5*e,
                          same=6,over=2,defined=8)]
        np.testing.assert_allclose(f.split_axis(row),[part,(1-part)/2,(1-part)/2,.75,.25])
    fake_times=[dict(q,age=i) for i in f.AGES]
    report=io.StringIO()
    with patch('aim_note.runtime'),contextlib.redirect_stdout(report):
        f.render(stats,{'I':{'steps':2097152000}},fake_times,None)
    s=report.getvalue()
    for i in f.AGES:
        assert s.count(f'(aimPoint{i}.json)')==1 and s.count(f'(aimMotion{i}.json)')==1
    for i in f.EFFECTS:
        assert all(f.cell(stats['items'][i+'_'+h],4) in s for h in f.KEYS)
        assert all(f.cell(stats['items'][f'{i}_{j}']) in s for j in f.AGES)
    with tempfile.TemporaryDirectory() as root:
        p=Path(root)/'dummy.png'
        chart(p,stats)
        assert p.stat().st_size>50000
    print('PASS 132 entries, 56 rate vectors, outcome balances, target interaction, seven invalid summaries and chart')


if __name__=='__main__':
    test()

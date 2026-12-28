"""Independent table arithmetic, failure modes, and chart smoke test on synthetic trials."""
from pathlib import Path
import io,json,contextlib,tempfile
from unittest.mock import patch
import numpy as np
import focus_note as f
from focus_chart import render as chart
from focus_effects import analyze


def fixture():
    rng=np.random.default_rng(89474)
    slots=rng.integers(64,size=(5,5,4096))
    vals={}
    for m,t in f.ORDER:
        p=.989+.0015*rng.standard_normal()
        if m in ('meanredo','riskmean'):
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
    for w,i,j in ((7,'G','E'),(8,'F','E')):
        o='H' if w==7 else 'C'
        d=c[:,:,idx(i)]-c[:,:,idx(j)]-c[:,:,idx(o)]+c[:,:,idx('A')]
        np.testing.assert_array_equal(d.mean(2),a[w])
    reject(stats,lambda z:z['items']['E_A_mean'].update(pp=500))
    reject(stats,lambda z:z['items']['linear_interaction_shift'].update(joint=[-1.,800.]))
    reject(stats,lambda z:z.update(seed=0))
    reject(stats,lambda z:z['decisions']['G_P'].update(average=None))
    reject(stats,lambda z:z['counts'][0][0].__setitem__(0,-1))
    reject(stats,lambda z:z['order'].reverse())
    q=f.read(Path(__file__).resolve().parent/'focusMotion73.json')
    q['rows']=dict(zip(f.METHODS,q['rows'].values(),strict=True))
    fake_times=[dict(q,age=i) for i in f.AGES]
    report=io.StringIO()
    with patch('focus_note.runtime'),contextlib.redirect_stdout(report):
        f.render(stats,{'E':{'steps':2097152000}},fake_times,None)
    s=report.getvalue()
    q=np.asarray(stats['counts']).reshape(3,5,7,8)
    table=f.fork_delta(q)
    assert '加入成败差后，能否超过不分裂？' in s
    for j,mask in enumerate(([4],range(4),range(5))):
        a,p,b,e,w,_,_=q[0,list(mask)].sum((0,2))
        np.testing.assert_array_equal(table[j],[e-a,w-e,b-a,(w-b)-(e-a),w-b,w-p])
    for i in f.AGES:
        assert s.count(f'(redoPoint{i}.json)')==1 and s.count(f'(redoMotion{i}.json)')==1
    for i in f.EFFECTS:
        assert all(f.cell(stats['items'][i+'_'+h],4) in s for h in f.KEYS)
        assert all(f.cell(stats['items'][f'{i}_{j}']) in s for j in f.AGES)
    with tempfile.TemporaryDirectory() as root:
        p=Path(root)/'dummy.png'
        chart(p,stats)
        assert p.stat().st_size>50000
    print('PASS 132 entries, 56 rate vectors, outcome balances, two interactions, six invalid summaries and chart')


if __name__=='__main__':
    test()

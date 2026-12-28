"""Exercise the reader, 44 comparisons and row totals from fabricated pool summaries."""
import contextlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from subset_config import FORMAL,PILOT,TUNING,METHODS
from subset_note import render,get
from subset_stats import run
from test_subset_stats import arrays


def make(i,mode):
    rng=np.random.default_rng(101+i)
    movement=1 if mode=='aligned' else 0
    return (rng.normal(size=(2,3,4,12))+movement,
            rng.normal(size=(3,4,2,15))*.1+.2*movement,rng.uniform(size=3))


def mock(ids,part,mode):
    g,u,h=map(np.stack,zip(*(make(i,mode) for i in ids)))
    if mode=='centered':
        g-=g.mean(0)
        u-=u.mean(0)
    (within,other,spread,shuffle),(first,second,order,dispersion,power)=arrays(g,u,h)
    rows=[]
    for j,i in enumerate(ids):
        cover=[dict(count=0,failed=[0]*5,mass=[0.]*5,energy=0.) for _ in range(5)]
        cover[1]=dict(count=4*4096,failed=[4]*5,mass=[4.]*5,energy=24.)
        group=dict(original_energy=6.,final_energy=6.,before=[5.,5.],after=[5.,5.],replaced=500)
        selection=dict(groups=[group]*4,settings=TUNING,trace=[[1.,1.,1.,1.,4.]]*5)
        entries={}
        for k,m in enumerate(METHODS):
            a=np.zeros((3,5,6))
            a[0]=[500,5,4,9,11,10]
            a[1]=[100,1,1,10,3,8]
            a[2]=[200,0,0,120,8,4]
            a[2,0,0]+=32*4096-4000
            a[:,:,-1]*=1-k*.19
            a[2,1,4]*=1+k*.1
            entries[m]=[dict(relative_sweep=.001,account=a.tolist())]*4
        card=dict(coverage=cover,failed=20,selection=selection,entries=entries)
        rows.append(dict(index=i,parameter='p',lr=.001,cards=[card,card],self=within[j].tolist(),
                         other=other[j].tolist(),within=spread[j].tolist(),shuffle=shuffle[j].tolist(),
                         updates=dict(self=first[j].tolist(),other=second[j].tolist()),order=order[j].tolist(),
                         dispersion=dispersion[j].tolist(),second=power[j].tolist()))
    return dict(rows=rows,actor='s',network='n',gpu=[2,3],part=part,methods=METHODS)


def main():
    for mode in ('aligned','centered'):
        with TemporaryDirectory() as d:
            root=Path(d)
            formal=root/'subsetGram97formal.json'
            pilot=root/'subsetGram97pilot.json'
            stats=root/'subsetResults97.json'
            formal.write_text(json.dumps(mock(FORMAL,'formal',mode)))
            pilot.write_text(json.dumps(mock(PILOT,'pilot',mode)))
            r=run(formal)
            stats.write_text(json.dumps(r))
            assert r==get(root)
            s=StringIO()
            with contextlib.redirect_stdout(s):
                render(r)
            txt=s.getvalue()
            assert txt.count('%,')==0 and 'nan' not in txt and '段内未见终止' in txt
            assert txt.count('不可估')==(0 if mode=='aligned' else 10)
            assert '行梯度平方和变化 -38.00%' in txt
            assert '44 项中 '+str(len(r['rows'])) in txt
            damaged=json.loads(pilot.read_text())
            damaged['rows'][0]['parameter']='wrong'
            pilot.write_text(json.dumps(damaged))
            try:
                get(root)
            except AssertionError:
                pass
            else:
                raise AssertionError('pilot mismatch')
    print('roundtrip, 44 ratios, undefined projections, altered initial parameter and power accounting passed')


if __name__=='__main__':
    main()

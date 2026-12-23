"""Synthetic fixtures exercise task conservation, ordering and exact zero crossings."""
import copy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.figure import Figure
from matplotlib.text import Text

from catalog_chart import ORDER,CONTROL,TASKS,table,plot


def fixture(k):
    r=dict(tasks=list(TASKS),reference=CONTROL,closed_endpoint=True,at=59000,bootstrap=5000,
           totals={},counts={},pairs={})
    c=dict(scores={},models={})
    d=dict(methods={},baseline_radius=.116*k)
    base=np.array([20135,20294,20302,20310,19789])
    differences=np.array([[22,0,34,-16,67],[-6,-24,0,4,-38],[15,-8,-23,13,95],
                          [30,40,19,19,154],[0,3,-8,-6,11],[31,24,-3,17,72],[16,40,35,-13,29]])
    for i,m in enumerate((*ORDER,CONTROL,'adaptive')):
        change=(k*differences[i]).astype(int) if m in ORDER else np.zeros(5,dtype=int)
        row=base+change
        c['models'][m]=dict(by_task=row.tolist())
        n=c['scores'][m]=int(row.sum())
        r['counts'][m]=dict(clean=n)
        r['totals'][m+'59']=dict(success=n,by_task=row.tolist(),safety=(20480-row).tolist(),timeout=[0]*5)
        if m in ORDER:
            net=int(change.sum())
            pp=net/1024
            a=d['baseline_radius']
            d['methods'][m]=dict(pp=pp,net=net,simultaneous=[pp-a,pp+a])
            z=dict(net=net,by_task=change.tolist(),by_bank=[0,0,0,0,net],macro=dict(pp=pp))
            r['pairs'][m+'_minus_'+CONTROL]=dict(outcomes=dict(clean=z))
    d['order']=sorted(ORDER,key=lambda m:-c['scores'][m])
    d['selected']=c['selected']=d['order'][0]
    return r,d,c


def reject(r,d,c):
    try:
        table(r,d,c)
    except AssertionError:
        return
    raise AssertionError('accepted a mismatched screening chart')


def check(fig):
    fig.canvas.draw()
    render=fig.canvas.get_renderer()
    seen=[]
    for v in fig.findobj(Text):
        if not v.get_visible() or not v.get_text():
            continue
        b=v.get_window_extent(render)
        if b.width<=0 or b.height<=0:
            continue
        assert b.x0>=0 and b.y0>=0 and b.x1<=fig.bbox.width and b.y1<=fig.bbox.height,v.get_text()
        for t,u in seen:
            assert not b.overlaps(u),(t,v.get_text())
        seen.append((v.get_text(),b))
    assert len(seen)>=70


def test(tmp):
    r,d,c=fixture(1.)
    wrong=copy.deepcopy(r)
    v=wrong['pairs']['flowtree_minus_flatplain']['outcomes']['clean']
    v['by_task'][0]+=1
    v['by_task'][1]-=1
    reject(wrong,d,c)
    wrong=copy.deepcopy(d)
    wrong['order'][-2:]=reversed(wrong['order'][-2:])
    reject(r,wrong,c)
    wrong=copy.deepcopy(d)
    wrong['methods'][ORDER[0]]['simultaneous'][0]-=.03
    reject(r,wrong,c)
    original=Figure.savefig
    def save(fig,*args,**kwargs):
        check(fig)
        original(fig,*args,**kwargs)
    Figure.savefig=save
    try:
        for k in [0.,.03,2.5,1.]:
            r,d,c=fixture(k)
            values=table(r,d,c)
            assert len(values)==7
            if k==0:
                assert [v[0] for v in values]==list(ORDER)
            target=tmp/'screen.png'
            plot(values,c['scores'][CONTROL],target)
            assert target.stat().st_size>10000
    finally:
        Figure.savefig=original


if __name__=='__main__':
    assert len(sys.argv) in (1,2)
    if len(sys.argv)==2:
        test(Path(sys.argv[1]))
    else:
        with TemporaryDirectory() as folder:
            test(Path(folder))
    print('PASS chart order, contrasts, task totals, zero case and layout')

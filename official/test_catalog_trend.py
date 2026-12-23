"""Positive and negative plot fixtures. No training record is used to render the test view."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
from matplotlib.figure import Figure
from matplotlib.text import Text

from catalog_progress import ORDER, METHODS, CONTROL, AGES, validate, table
from catalog_trend import draw


def fixture(age):
    n=[100670,100774,100786,100585,101477][age-55]
    x=[13,75,-111,-265,0,26,100]
    d=dict(reference=CONTROL,at=age*1000,closed_endpoint=age==59,bootstrap=5000,
           order=[k+str(age) for k in METHODS],counts={'adaptive54':dict(clean=100823)},
           totals={},pairs={},training={})
    for i,m in enumerate(METHODS):
        v=n+(x[(i+age)%7] if m in ORDER else 0)
        good=[v//5]*4+[v-4*(v//5)]
        safety=[20480-y-30 for y in good]
        key=m+str(age)
        d['totals'][key]=dict(success=v,by_task=good,safety=safety,timeout=[30]*5)
        d['counts'][m]=dict(clean=v,safety=sum(safety),timeout=150,by100=90000,by200=96000,by350=v)
        d['training'][key]=dict(entropy_on=min(4000,(age-54)*1000),entropy_off=1000*int(age==59))
    pairs=[(k,CONTROL) for k in ORDER]
    for k in ORDER:
        pairs.extend([(k,'adaptive'),(k,ORDER[(ORDER.index(k)+1)%len(ORDER)])])
    for a,b in pairs:
        z=(np.array(d['totals'][a+str(age)]['by_task'])-d['totals'][b+str(age)]['by_task']).tolist()
        diff=sum(z)
        out=dict(by_task=z,by_bank=z,net=diff,won=max(diff,0),lost=max(-diff,0),
                 macro=dict(pp=diff/1024,interval=[diff/1024-.1,diff/1024+.1]))
        d['pairs'][a+'_minus_'+b]=dict(candidate=a,reference=b,outcomes=dict(clean=out))
    return d


def test(dest):
    p={k:fixture(k) for k in AGES}
    for k,v in p.items():
        validate(v,k)
    values,delta=table(p)
    assert delta.shape==(7,5) and (delta==0).any() and delta.min()<0<delta.max()
    for field in ('safety','by100'):
        bad=deepcopy(p[59])
        bad['counts'][CONTROL][field]=102400
        try:
            validate(bad,59)
        except AssertionError:
            continue
        raise AssertionError(field)
    base=Figure.savefig
    def inspect(self,*args,**kwargs):
        self.canvas.draw()
        r=self.canvas.get_renderer()
        boxes=[]
        for t in self.findobj(Text):
            if not (t.get_visible() and t.get_text()):
                continue
            b=t.get_window_extent(r)
            if not self.bbox.contains(*b.p0) or not self.bbox.contains(*b.p1):
                raise AssertionError(('bounds',t.get_text()))
            for x,name in boxes:
                assert not x.overlaps(b),(name,t.get_text())
            boxes.append((b,t.get_text()))
        assert len(boxes)>=70
        return base(self,*args,**kwargs)
    try:
        Figure.savefig=inspect
        draw(values,delta,dest,True)
    finally:
        Figure.savefig=base
    assert dest.read_bytes().startswith(b'\x89PNG')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        test(Path(sys.argv[1]) if len(sys.argv)>1 else Path(tmp)/'preview.png')
    print('PASS checkpoint panel, costs, signs, chart bounds and text separation')

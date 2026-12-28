"""Exercise both render paths and fail closed on a reversed interaction sign."""
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
import numpy as np
import twin_cross_note as q


def check(small):
    start=101793 if small else 101378
    slots=(92,) if small else q.AGES
    rec={}
    for a in slots:
        for m,s in zip((*q.HISTORY,*q.CODES),(start,101416,101472,101310,101391,101402,101430,101512),strict=True):
            b=np.full(5,20480)
            b[1]-=102400-s+(92-a if m in q.CODES else 0)
            rec[m,a]=np.array([b,20480-b,np.zeros_like(b)])
    def entry(pp):
        return dict(pp=pp,joint=[pp-.1,pp+.1],
                    direction='positive' if pp>.1 else 'negative' if pp<-.1 else 'unresolved')
    items={}
    for k,count in zip(q.NAMES,[39,110,11,82,71,81,92,120,202],strict=True):
        for a in slots:
            items[k if small else f'{k}_{a}']=entry(count/1024)
        if not small:
            items[k+'_mean']=entry(count/1024)
    d=dict(family=len(items),items=items)
    assert (q.check(d,rec,small)['interaction']==71).all()
    with patch.object(q,'collect',return_value=(d,rec)),redirect_stdout(StringIO()) as f:
        q.report(None,small)
    s=f.getvalue()
    assert '(11−10)−(01−00)' in s and '71.00' in s and '92' in s
    items['interaction' if small else 'interaction_mean']['pp']*=-1
    try:
        q.check(d,rec,small)
    except AssertionError:
        return len(s)
    raise AssertionError('reversal')


if __name__=='__main__':
    print('TWIN_NOTES_OK',check(False),check(True))

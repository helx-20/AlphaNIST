"""Bind six outcome counts to the model-level fixed-five manifest."""
import numpy as np
from five_development import summary
from fixed_five import verify
from force_panel import ENDS


def verify_reasons(d):
    names=d['order']
    assert list(d['ends'])==list(ENDS)
    assert len(d['codes'])==len(names)==len(d['training'])
    assert len(set(d['codes']))==len(names)
    assert set(d['codes'])==set(d['training'])==set(d['counts'])==set(d['by_bank'])
    verify(d)
    assert list(d['banks'])==[r['seed'] for r in d['records']]
    assert d['totals']==summary(d['records'],names)
    for key,name in zip(d['codes'],names,strict=True):
        t=d['totals'][name]
        assert d['training'][key]['sha']==t['sha']
        by=np.asarray(d['counts'][key])
        per=np.asarray(d['by_bank'][key])
        assert by.shape==(6,5) and per.shape==(5,6)
        assert by.dtype.kind in 'iu' and per.dtype.kind in 'iu' and min(by.min(),per.min())>=0
        np.testing.assert_array_equal(by.sum(1),per.sum(0))
        assert by[0].tolist()==t['by_task'] and by[5].tolist()==t['timeout']
        assert by[1:5].sum(0).tolist()==t['safety']
        for row,r in zip(per,d['records'],strict=True):
            x=r['models'][name]
            assert row[0]==x['success'] and row[1:5].sum()==sum(x['safety']) and row[5]==sum(x['timeout'])
    return d


def seal(d,codes,names):
    assert not set(d).intersection(('totals','order','ends','codes'))
    names=list(names)
    return verify_reasons(dict(d,order=names,totals=summary(d['records'],names),
                               ends=list(ENDS),codes=list(codes)))

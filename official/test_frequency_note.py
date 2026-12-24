"""Validate the generated report using archived counts only, isolated in a temporary directory."""
import contextlib
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from frequency_note import show
from state_risk import digest


def prepare(dest):
    ref='long69moreplain65.json'
    f=Path(__file__).with_name(ref)
    (dest/ref).write_bytes(f.read_bytes())
    a=json.loads(f.read_bytes())
    d={k:deepcopy(a[k]) for k in ('at','records','tasks','trials','slots','manifest','bootstrap','machine')}
    def stamp(v):
        return sha256(v.encode()).hexdigest()
    def paired(left,right):
        return dict(moreplain65=left,freq65=right)
    d['order']=['freq65','moreplain65']
    d['reused']={ref:digest(f)}
    info=a['training']['moreplain65']
    h=stamp('fixture')
    d['training']=paired(info,dict(info,sha=h,pilot=stamp('pilot'),changes=[dict(at=32000)]))
    for i,r in enumerate(d['records']):
        item=r['models']['moreplain65']
        r['models']=paired(item,dict(item,sha=h,record=stamp(str(i))))
        r['logs']=paired(r['logs']['moreplain65'],dict(fixture=True))
    b=a['totals']['moreplain65']
    d['totals']=paired(b,dict(b,sha=h))
    counts=a['counts']['moreplain65']
    d['counts']=paired(counts,counts)
    d['simultaneous']=dict(labels=['difference65'],intervals={'difference65':[0.,0.]})
    d['pairs']={k:dict(difference65=dict(net=0,by_task=[0]*5,by_bank=[0]*5,won=0,lost=0,
                                 coefficients=paired(-1,1),macro=dict(pp=0.,interval=[0.,0.]))) for k in counts}
    path=dest/'frequency65.json'
    path.write_text(json.dumps(d))
    return path,d


def test():
    with TemporaryDirectory() as temp:
        folder=Path(temp)
        path,d=prepare(folder)
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            show(folder,65)
        s=out.getvalue()
        assert '98.805%' in s and '中间检查点' in s and '\\n' not in s
        d['training']['freq65']['changes']=[]
        path.write_text(json.dumps(d))
        try:
            show(folder,65)
        except AssertionError:
            return
        raise AssertionError('missing 65k update accepted')


if __name__=='__main__':
    test()
    print('Cadence note passed, missing first extra update rejected')

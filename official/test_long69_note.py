"""Test reports with temporary, relabelled fixtures from the already published suite."""
import contextlib
import io
import json
from pathlib import Path
import tempfile

from long69_note import KINDS,PREVIOUS,key,series,show,record
from long69_report import design
from test_long69 import reject


def dummy(folder,kind,t):
    fixture=json.loads(Path(__file__).with_name('grow63.json').read_bytes())
    group,names,terms=design(kind,t)
    start=59000 if kind=='span' else 64000
    base=PREVIOUS[kind]+str(start//1000)
    rename={base:'flowplain58',key(kind,t):'growplain63'}
    if kind!='span':
        rename[PREVIOUS[kind]+'65']='flowplain59'
    if t==69000:
        rename[key(kind,68000)]='growtree63'
    def project(src):
        return {k:src[rename[k]] for k in names}
    d={k:fixture[k] for k in ('trials','machine','slots','manifest','tasks','records','bootstrap')}
    d.update(group=list(group),order=names,at=t)
    for tag in ('training','totals','counts'):
        d[tag]=project(fixture[tag])
    for k in names:
        if k.startswith(kind):
            age=int(k[-2:])*1000
            d['training'][k].update(parent=d['training'][base]['sha'],age=age,
                                    entropy_on=age-start if kind=='span' else min(age,68000)-start,
                                    entropy_off=0 if kind=='span' else max(0,age-68000))
    for r in d['records']:
        for tag in ('logs','models'):
            r[tag]=project(r[tag])
    d['pairs']={}
    for metric in ('clean','safety','timeout','by100'):
        d['pairs'][metric]={}
        for label,coeff in terms.items():
            n=sum(c*d['counts'][k][metric] for k,c in coeff.items())
            d['pairs'][metric][label]=dict(coefficients=coeff,net=n,won=max(0,n),lost=max(0,-n),
                by_bank=[n,0,0,0,0],by_task=[n,0,0,0,0],macro=dict(pp=n/1024,interval=[-1,1]))
    f=folder/f'long69{kind}{t//1000}.json'
    f.write_text(json.dumps(d))
    return d,f


def test():
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for kind in KINDS:
            age=60000 if kind=='span' else 65000
            d,f=dummy(folder,kind,age)
            result=io.StringIO()
            with contextlib.redirect_stdout(result):
                show(folder,kind,age)
            assert '102,400' in result.getvalue() and f.name in result.getvalue()
            assert ('原 65,000' in result.getvalue())==(kind!='span')
            name=key(kind,age)
            d['training'][name]['parent']='0'*64
            f.write_text(json.dumps(d))
            reject(series,folder,kind,age)
            d,f=dummy(folder,kind,69000)
            record(folder,kind,69000)
            d['counts'][key(kind,69000)]['by100']+=1
            f.write_text(json.dumps(d))
            reject(record,folder,kind,69000)


if __name__=='__main__':
    test()
    print('Single trajectory report, parent, earlier cooldown and cross-checks passed')

"""Use temporary fixture records only. Do not create or run any new evaluation bank."""
import contextlib
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile

from long69_panel import KINDS,PREVIOUS,read,show,families
from long69_report import design
from test_long69 import reject


def digest(name):
    return sha256(('fixture-'+name).encode()).hexdigest()


def fixture(folder,which,t,source):
    group,names,terms=design(which,t)
    d=deepcopy({k:source[k] for k in ('trials','machine','slots','manifest','tasks','records','bootstrap')})
    d.update(group=list(group),order=names,at=t,training={},totals={},counts={},pairs={},simultaneous={})
    for m in names:
        legacy=('flowplain58','flowtree58','flowplain59','flowtree59','growplain63','growtree63')
        ref=legacy[sum(m.encode())%6]
        age=int(m[-2:])*1000
        d['training'][m]=dict(sha=digest(m),age=age)
        k=m[:-2]
        if k in KINDS:
            start=59000 if k=='span' else 64000
            d['training'][m].update(parent=digest(PREVIOUS[k]+str(start//1000)),
                                    entropy_on=age-start if k=='span' else min(age,68000)-start,
                                    entropy_off=0 if k=='span' else max(0,age-68000))
        d['totals'][m]=dict(source['totals'][ref],sha=digest(m))
        d['counts'][m]=source['counts'][ref]
        for i,z in enumerate(d['records']):
            z['models'][m]=dict(source['records'][i]['models'][ref],sha=digest(m),record=digest(m+'-'+str(i)))
            z['logs'][m]=dict(fixture=digest(str(i)+'-'+m))
    for z in d['records']:
        for k in ('models','logs'):
            z[k]={m:z[k][m] for m in names}
    for field in ('clean','safety','timeout','by100'):
        d['pairs'][field]={}
        for label,c in terms.items():
            n=sum(v*d['counts'][m][field] for m,v in c.items())
            d['pairs'][field][label]=dict(coefficients=c,by_task=[n,0,0,0,0],by_bank=[n,0,0,0,0],
                net=n,macro=dict(pp=n/1024,interval=[n/1024-.08,n/1024+.08]),won=max(n,0),lost=max(-n,0))
    if which in ('all','pool'):
        for family,target in [('own_earlier_endpoint',None),('versus_uniform','moreflat69')]:
            labels=[k+'69_minus_'+(target or PREVIOUS[k]+'65') for k in KINDS[:2]]
            pp={l:d['pairs']['clean'][l]['macro']['pp'] for l in labels}
            d['simultaneous'][family]=dict(labels=labels,metric='clean',radius=.125,
                    intervals={l:[p-.125,p+.125] for l,p in pp.items()})
    f=folder/f'long69{which}{t//1000}.json'
    f.write_text(json.dumps(d))
    return d,f


def test():
    x=json.loads(Path(__file__).with_name('grow63.json').read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for k in KINDS:
            for t in range(60000 if k=='span' else 65000,69001,1000):
                fixture(folder,k,t,x)
        from long69_source import check_schedule
        from long69_note import series
        good=dict(entropy_on=10000,entropy_off=0)
        check_schedule('span',69000,good)
        reject(check_schedule,'moreplain',69000,good)
        bad=dict(entropy_on=9000,entropy_off=1000)
        reject(check_schedule,'span',69000,bad)
        series(folder,'span',69000)
        path=folder/'long69span69.json'
        original=path.read_bytes()
        changed=json.loads(original)
        changed['training']['span69'].update(bad)
        path.write_text(json.dumps(changed))
        reject(series,folder,'span',69000)
        path.write_bytes(original)
        for g in ('pair','pool','all'):
            d,f=fixture(folder,g,69000,x)
            out=StringIO()
            with contextlib.redirect_stdout(out):
                show(folder,g)
            assert '69,000' in out.getvalue() and ('差距变化' in out.getvalue())==(g!='pair')
            if g!='pair':
                bad=deepcopy(d)
                bad['simultaneous']['versus_uniform']['radius']+=.02
                reject(families,bad,g)
            d['records'][0]['logs']['moretree69']['fixture']=digest('inconsistent')
            f.write_text(json.dumps(d))
            reject(read,folder,g)


if __name__=='__main__':
    test()
    print('three endpoint panels, earlier series and negative checks passed')

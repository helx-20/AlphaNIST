"""Reconcile count changes with the allocation of actions and the local failure rates."""
from collections import defaultdict
import json
from pathlib import Path
import sys


def parts(rows,other,field,group):
    """Average the two orders of changing exposure and rate. No counterfactual policies."""
    def collect(values):
        totals=defaultdict(lambda:[0,0])
        for j,r in enumerate(values):
            assert 0<=r[field]<=r['steps']
            pair=totals[group(j)]
            pair[0]+=r['steps']
            pair[1]+=r[field]
        return totals
    assert len(rows)==len(other)
    x,y=map(collect,(rows,other))
    assert x.keys()==y.keys()
    out=[]
    for k,(a,m) in x.items():
        b,n=y[k]
        assert min(a,b)>0
        allocation=(b-a)*(m/a+n/b)*.5
        rate=(a+b)*(n/b-m/a)*.5
        assert abs(n-m-allocation-rate)<1.e-6
        out.append(dict(index=k,net=n-m,allocation=allocation,rate=rate,
                        ordinary_per_10k=10000*m/a,method_per_10k=10000*n/b))
    return dict(totals={k:sum(r[k] for r in out) for k in ('net','allocation','rate')},
                groups=out)


def run(d):
    assert d['order']=='tag * 5 + task' and len(d['tasks'])==5 and len(d['tags'])==7
    a=d['training']['ordinary']
    assert len(a['cells'])==35
    keys=dict(task=lambda i:i%5,tag=lambda i:i//5,cell=lambda i:i)
    out={}
    for name,b in d['training'].items():
        if name=='ordinary':
            continue
        assert a['all']['steps']==b['all']['steps']
        out[name]={}
        for key in ('failed','safety','early','timeout'):
            gap=b['all'][key]-a['all'][key]
            out[name][key]={}
            for label,f in keys.items():
                result=parts(a['cells'],b['cells'],key,f)
                assert result['totals']['net']==gap
                out[name][key][label]=result
        for k in keys:
            for col in ('net','allocation','rate'):
                x=out[name]
                def amount(field):
                    return x[field][k]['totals'][col]
                assert abs(amount('safety')+amount('timeout')-amount('failed'))<1.e-6
    return out


if __name__=='__main__':
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text())),indent=2,allow_nan=False))

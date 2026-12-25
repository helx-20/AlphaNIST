"""Measure test resolution before the new 72k restart. Recompute every older paired slot."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import along_panel
import renew_report
from grow_progress import same
from state_risk import digest
from sprint_stats import analyze


def previous(root):
    a,x,t=renew_report.collect(root,('plain','price'),(73,74,75,76))
    b,y,u=along_panel.collect(root,'price',along_panel.plan('price'))
    np.testing.assert_array_equal(t,u)
    documents={}
    for i in range(73,77):
        for m in ('price','plain'):
            key=renew_report.label(m,i)
            file=Path(f'renewprice{i}.json' if m=='price' else f'steady76plain{i}.json')
            same(a,json.loads(file.read_bytes()),[key])
            documents[file.name]=digest(file)
            if i==76:
                assert a['training'][key]==b['training'][key]
                for k in ('clean','safety','timeout','by100'):
                    np.testing.assert_array_equal(x[key][k],y[key][k])
    docs=dict(documents,**b['inputs'])
    assert len(docs)==16
    series={}
    for age in range(73,81):
        for m in ('price','plain'):
            if age<=76:
                name=renew_report.label(m,age)
                mat=x[name]
            else:
                name=along_panel.control(age) if m=='plain' else f'n80price{age}'
                mat=y[name]
            series[(m,age)]=mat['clean']
    return series,t,docs


def precision(root):
    data,slots,src=previous(root)
    raw={str(i):int(data['price',i].sum()-data['plain',i].sum()) for i in range(73,81)}
    stats=analyze(data,slots,True)
    mean=stats['items']['price_plain_mean']
    assert abs(mean['pp']-np.mean(list(raw.values()))*100/102400)<1.e-10
    assert len(stats['items'])==11 and not stats['undefined']
    return dict(difference=raw,stats=stats,inputs=src)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(precision(Path(sys.argv[1])),indent=2,allow_nan=False))

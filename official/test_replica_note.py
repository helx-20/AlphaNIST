"""In-memory formatter test. Historical 55k lanes exercise signs only and never become a run."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import sys
import numpy as np
import torch

from global_suite import run
from replica_note import endpoint, key, show, stable, AGES, CONTROL
from replica_suite import effect


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('bad report accepted')


def test(root):
    old,panel,slots=run(root,55000)
    seeds=[142,144]
    method='pooltree'
    # Reuse real prior endpoints to exercise signs. The fixture does not write a lock or trained record.
    for names in [('poolplain','pooltree','flowtree','flowplain'),('pooltree','poolplain','flowtree','flowplain')]:
        z=np.stack([panel[m] for m in names]).reshape(2,2,2,*slots.shape)
        summary,changes=effect(z,slots)
        def stage(age):
            d=deepcopy(old)
            order=[key(m,s,age) for s in seeds for m in (CONTROL,method)]
            for field in ('training','totals'):
                d[field]={k:d[field][m+'55'] for k,m in zip(order,names,strict=True)}
            for i,(k,m) in enumerate(zip(order,names,strict=True)):
                t=d['training'][k]
                t.update(age=age,round=1,seed=seeds[i//2],method=method if i%2 else CONTROL,
                         initial=[i,i+1],choice='fixture',entropy_on=min(4000,age-54000),
                         entropy_off=max(0,age-58000))
                t['training']=[[v*((age-54000)//1000) for v in row] for row in t['training']]
                a=d['totals'][k]
                a.update(vs_start=a['success']-100823,vs_official59=a['success']-100834,
                         by100=int(((panel[m][0]==0)&(panel[m][1]<=100)).sum()))
            for r in d['records']:
                for field in ('models','logs'):
                    r[field]={k:r[field][m+'55'] for k,m in zip(order,names,strict=True)}
            d.update(at=age,order=order)
            return d
        d=stage(59000)
        d.update(seeds=seeds,selected=method,choice='fixture',round=1,passed=summary['passed'],
                 control=CONTROL,effect=summary,change=changes)
        assert endpoint(d,method,'fixture',1)==(names[0]=='poolplain')
        pairs=summary['pairs']
        st=dict(endpoint='fixture-sha',selected=method,seeds=seeds,ages=list(AGES),
                net=[[p['net'] for p in pairs] for _ in AGES],total=[p['net'] for p in pairs],
                mean=summary['average'],consistently_positive=all(p['net']>0 for p in pairs),
                intervals=dict(first=pairs[0]['ci'],second=pairs[1]['ci'],mean=summary['ci']),
                stages=[{k:v for k,v in stage(age).items() if k in ('at','totals','training','records')}
                        for age in AGES[:-1]])
        stable(d,st,'fixture-sha')
        out=StringIO()
        with redirect_stdout(out):
            show(d,st)
        assert ('未通过' in out.getvalue())==bool(not d['passed'])
        reject(lambda:endpoint(dict(d,passed=not d['passed']),method,'fixture',1))
        reject(lambda:endpoint(d,method,'wrong',1))
        reject(lambda:stable(d,st,'wrong'))
        bad=deepcopy(st)
        bad['net'][1][1]+=1
        reject(lambda:stable(d,bad,'fixture-sha'))
        bad=deepcopy(d)
        bad['change']['safety'][0]+=1
        reject(lambda:endpoint(bad,method,'fixture',1))
        bad=deepcopy(d)
        bad['effect']['pairs'][0]['by_task'].reverse()
        reject(lambda:endpoint(bad,method,'fixture',1))


if __name__=='__main__':
    torch.set_num_threads(2)
    test(Path(sys.argv[1]))
    print('in-memory report checks passed')

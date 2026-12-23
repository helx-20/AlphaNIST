from copy import deepcopy
from global_forward_note import ENDS,TASKS,check


def case():
    values=[(0,'pre-existing'),(64000,'flowplain'),(64000,'flowtree'),
            (128000,'flowplain'),(128000,'flowtree')]
    ref={k:('net'+str(i),'file'+str(i)) for i,k in enumerate(values)}
    top={k:dict(target=float(k),coverage=2*float(k),safety=8*float(k),timeout=2*float(k)) for k in ['0.01','0.1']}
    v=dict(observed=.05,predicted=.03,brier=.04,top=top,
           by_task={k:dict(global_top1_captured=.004) for k in TASKS})
    data=dict(complete=100,distinct=60,ess=84,counts=[95,4,1],weighted=[95.,4.,1.],
              first=128001,last=159650,end=ENDS[-1],
              models=[dict(at=a,fit=b,classifier=ref[a,b][0],model=ref[a,b][1],
                           used_for_draws=(i==3),weighted=deepcopy(v)) for i,(a,b) in enumerate(values)])
    return data,ref


def reject(f):
    r,p=case()
    f(r)
    try:
        check(r,2,p)
    except (AssertionError,KeyError):
        return
    raise ValueError('corrupt window accepted')


if __name__=='__main__':
    r,p=case()
    check(r,2,p)
    reject(lambda r:r.update(first=128000))
    reject(lambda r:r.update(last=159651))
    reject(lambda r:r['models'][0].update(used_for_draws=True))
    reject(lambda r:r['models'][2].update(at=130000))
    reject(lambda r:r['models'][3].update(model='bad'))
    reject(lambda r:r['models'][3]['weighted']['top']['0.01'].update(timeout=0.))
    reject(lambda r:r['models'][4]['weighted']['by_task'][TASKS[1]].update(global_top1_captured=.005))
    print('Forward-only windows and matched capture rates verified.')

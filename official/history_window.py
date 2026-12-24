"""One evaluation protocol. Average consecutive measured checkpoints, never multiple cooldown branches."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from fixed_five import STAMP,TASKS,verify

HERE=Path(__file__).resolve().parent
SNAP='665e235be8d0e14b9c1bfee23d990e8092344532f3523c3b931769883d594983'
N=102400


def file(stem):
    raw=(HERE/(stem+'.json')).read_bytes()
    return json.loads(raw),sha256(raw).hexdigest()


def check(point):
    assert type(point['age']) is int and point['age']%1000==0
    assert point['trials']==N and point['success']==sum(point['by_task'])
    assert len(point['by_task'])==5 and all(type(z) is int and 0<=z<=20480 for z in point['by_task'])
    assert len(set(point['records']))==5 and all(len(h)==64 for h in [*point['records'],point['policy']])
    return {k:point[k] for k in ('age','policy','trials','success','by_task','records')}


def average(series):
    # For the first three checkpoints there are only 1, 2 or 3 values.
    assert list(series)==list(range(54,max(series)+1))
    assert len({v['policy'] for v in series.values()})==len(series)
    out=[]
    for a,x in series.items():
        assert x['age']==1000*a
        start=max(a-3,54)
        count=a-start+1
        num=sum(series[j]['success'] for j in range(start,a+1))
        out.append(dict(**check(x),start=start*1000,n=count,included=list(range(start*1000,(a+1)*1000,1000)),
                        sum_success=num,mean=num/(count*N)))
    return out


def extra(stem,key,age,before,heat):
    data,stamp=file(stem)
    verify(data)
    assert data['at']==age*1000
    x=data['totals'][key]
    r=data['training'][key]
    assert r['age']==age*1000 and r['sha']==x['sha'] and r['parent']==before
    assert r['entropy_off']==heat
    assert x['success']==data['counts'][key]['clean']
    return check(dict(age=age*1000,policy=x['sha'],trials=N,success=x['success'],
                      by_task=x['by_task'],records=[v['models'][key]['record'] for v in data['records']])),stamp


def collect(last_official,last_open,last_end):
    assert last_official>=61 and last_open>=68 and last_end>=69 and (last_end-69)%4==0
    assert last_end-1<=last_open and last_end in (69,73,85)
    d,h=file('trainingHistory72')
    assert h==SNAP and d['manifest']==STAMP and tuple(d['tasks'])==TASKS
    evidence={'trainingHistory72':h}
    def index(name):
        return {x['age']//1000:check(x) for x in d[name]}
    official=index('official')
    risk=index('risk')
    cool=index('cool')
    assert official[54]==risk[54] and tuple(cool)==(59,65,69)
    for a in range(62,last_official+1):
        if a<=69:
            label=f'long69span{a}'
            key=f'span{a}'
            start=59
        else:
            start=69+4*((a-70)//4)
            key=f'a{start+4}ppo{a}'
            label=f'stride{start+4}ppo{a}'
        official[a],evidence[label]=extra(label,key,a,official[start]['policy'],0)
    for a in range(69,last_open+1):
        k=68+4*((a-69)//4)
        label=f'reach73plain{a}' if a<=72 else f'steady{k+4}plain{a}'
        name=f'r73plain{a}' if a<=72 else f's{k+4}plain{a}'
        risk[a],evidence[label]=extra(label,name,a,risk[k]['policy'],0)
    for a in ([73] if last_end==73 else []):
        label=f'reach{a}plain{a}'
        cool[a],evidence[label]=extra(label,f'r{a}plain{a}',a,risk[a-5]['policy'],1000)
    if last_end==85:
        # The 85k finish is a separate restart from 84k. Intermediate off-entropy branches were not measured.
        cool[85],evidence['plateau85']=extra('plateau85','close85',85,risk[84]['policy'],1000)
    for a,v in cool.items():
        assert v['age']==a*1000 and a-1 in risk
        assert v['policy'] not in {p['policy'] for p in risk.values()}
    left,right=map(average,(official,risk))
    assert left[:1]==right[:1] and left[0]['age']==54000
    assert (right[3]['sum_success']-left[3]['sum_success'])==292
    return dict(first_age=54000,manifest=STAMP,trials=N,alignment=d['alignment'],tasks=list(TASKS),inputs=evidence,
                official=left,risk=right,cool=list(cool.values()))


if __name__=='__main__':
    print(json.dumps(collect(*map(int,sys.argv[1:])),indent=2,allow_nan=False))

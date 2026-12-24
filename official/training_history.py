"""Recount the original 8741 history and its five-bank continuations from lane records."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from five_banks import BANKS,BASE,OFFICIAL
from fixed_five import verify,SEEDS,STAMP,TASKS

HERE=Path(__file__).resolve().parent


def read(path):
    data=path.read_bytes()
    return json.loads(data),sha256(data).hexdigest()


def trials(path,seed,age):
    item,record=read(path)
    assert item['bank']==BANKS[seed] and item['horizon_steps']==375 and item['quick_per_task']==4096
    parts=item['trials']
    assert len(parts)==8 and len({r['sha'] for r in parts})==1
    pairing=sha256()
    total=[0]*5
    for j,r in enumerate(parts):
        assert r['factor']==.9 and r['seed']==seed+j and r['model']==f'model_{age}000.pt'
        assert r['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
        assert r['excluded']==0 and r['lane']==list(range(2560)) and len(r['slots'])==2560
        pairing.update(json.dumps([r[k] for k in ('initial','lane','task','tag','slots')]).encode())
        for lane,t,y,n in zip(r['lane'],r['task'],r['outcome'],r['length'],strict=True):
            m=lane//512
            assert 1<=n<=375 and r['names'][t]==TASKS[m] and len(y)==5 and any(y)
            total[m]+=int(y[3] and not any(y[:3]))
    return dict(success=sum(total),by_task=total,record=record,model=parts[0]['sha'],alignment=pairing.hexdigest())


def run(root):
    series={k:[] for k in ('single','official','risk','cool')}
    evidence={}
    layouts={}
    def point(role,age,location,report=None,label=None):
        if report:
            data,stamp=read(HERE/(report+'.json'))
            verify(data)
            evidence[report]=stamp
        counts=[0]*5
        records=[]
        for i,seed in enumerate(SEEDS if report else [8741]):
            path=root/'fiveBanks'/str(seed)/(label+'.json') if i or location is None else location
            v=trials(path,seed,age)
            assert v['alignment']==layouts.setdefault(seed,v['alignment'])
            if report:
                part=data['records'][i]['models'][label]
                assert v['record']==part['record'] and part['by_task']==v['by_task'] and part['sha']==v['model']
            else:
                original,_=read(path.with_name(path.stem+'-summary.json'))
                assert [original['tasks'][n]['success'] for n in TASKS]==v['by_task']
            records.append(v['record'])
            counts=[u+w for u,w in zip(counts,v['by_task'],strict=True)]
        if report:
            assert data['totals'][label]['by_task']==counts
        series[role].append(dict(age=age*1000,policy=v['model'],success=sum(counts),by_task=counts,
                                 trials=20480*len(records),records=records))
        if report and role=='official':
            p=data['records'][0]['models'][label]
            series['single'].append(dict(age=age*1000,policy=p['sha'],success=p['success'],by_task=p['by_task'],
                                         trials=20480,records=[p['record']]))
    early=root/'validation8741'
    for a in range(45,54):
        f='control' if a in (48,49) else 'valid'
        point('single',a,early/f'{f}-{a}000.json')
    prior,stamp=read(HERE/'endpointOrigin54.json')
    assert prior['manifest']==STAMP
    evidence['endpointOrigin54']=stamp
    rows=[]
    for i,seed in enumerate(SEEDS):
        path=early/'valid-53000.json' if i==0 else root/'search45'/'wave4'/str(seed)/'start.json'
        x=trials(path,seed,53)
        assert x['alignment']==layouts.setdefault(seed,x['alignment']) and x['model']==BASE
        rows.append(x)
    total=[sum(xs) for xs in zip(*(x['by_task'] for x in rows))]
    hist=dict(age=53000,policy=BASE,success=sum(total),by_task=total,trials=102400,records=[x['record'] for x in rows])
    assert hist['success']==prior['counts']['base53']['clean'] and hist['records']==prior['initial']['base53']
    point('official',54,early/'balancedStableA-54000.json','officialFive','official')
    assert series['official'][0]['policy']==OFFICIAL
    series['risk'].append(series['official'][0])
    for a in range(55,62):
        point('official',a,None,('catalog' if a<=59 else 'long69span')+str(a),
              ('adaptive' if a<=59 else 'span')+str(a))
    for start,end,group,prefix in [(55,59,'catalog','flowplain'),(59,65,'grow','growplain'),
                                   (65,69,'long69moreplain','moreplain')]:
        for a in range(start,end+1):
            point('cool' if a==end else 'risk',a,None,group+str(a),prefix+str(a))
    for key,expected in [('single',range(45,62)),('official',range(54,62)),('risk',range(54,69)),('cool',(59,65,69))]:
        assert [p['age'] for p in series[key]]==[n*1000 for n in expected]
    assert len(set(p['policy'] for k in ('risk','cool') for p in series[k]))==18
    return dict(manifest=STAMP,alignment=layouts,tasks=list(TASKS),reports=evidence,historical53=hist,**series)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

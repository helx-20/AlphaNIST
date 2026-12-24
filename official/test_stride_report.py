"""Check official segment boundaries, entropy schedules and same-age risk contrasts."""
from copy import deepcopy

from test_stride_build import fixture,reject
from stride_parent import compare,SIM
from stride_source import parse,device,release,TRAIN
from stride_report import route,check_schedule,earlier,key,risk_parse


def receipt(k):
    return compare(*fixture(1000*k))


def example(k,a):
    d=receipt(k)
    live=[1640,1638,1638,1638,1638]
    events=[]
    for at in range(k*1000+100,a*1000+1,100):
        events.append(dict(at=at,active=live,by_task=[[10,2] for i in range(5)],resets=[2]*5))
    r=dict(stem='AdaptiveLongS'+str(72+(k-69)//2)+'U4000',
           age=a*1000,seeds=[72+(k-69)//2,73+(k-69)//2],solver_faults=0,sim=SIM,code=TRAIN,
           parent=d['model']['sha'],parent_report=d['report'],model=dict(sha='new'),
           first=[dict(first=[v//2 for v in live]) for _ in range(2)],log='prefix',pilot='pilot',
           entropy_on=(a-k)*1000,entropy_off=0,lr=d['lr'],windows=events,
           total=dict(done=len(events)*10,steps=(a-k)*1000*262144),
           occupancy=dict(first=live,last=live,resets=[2*len(events)]*5))
    return d,r


def trial(label):
    if label.startswith('span'):
        a=int(label[4:])
        parent='adaptive59'
        birth=59
    elif label.startswith('more'):
        a=int(label[-2:])
        parent='grow'+label[4:-2]+'64'
        birth=64
    elif label.startswith('a'):
        birth,a=parse(label)
        parent='span69' if birth==69 else key(birth-4,birth)
    else:
        birth,m,a=risk_parse(label)
        parent='more'+m+'68' if birth==68 else f'r{birth+1}{m}{birth}'
    cool=1000 if label.startswith('r') and a==birth+5 else 0
    return dict(age=a*1000,parent=parent,sha=label,receipt='p'+str(birth),
                entropy_on=(a-birth)*1000-cool,entropy_off=cool)


def tests():
    for label in ('a073ppo73','a73ppo74','a73ppo69','a72ppo72','a73ppo070','r73plain73'):
        reject(parse,label)
    labels=set()
    for k in (69,73,97,101):
        for a in range(k+1,k+5):
            name=key(k,a)
            assert name not in labels and parse(name)==(k,a)
            labels.add(name)
            assert device(name,8741)==0 and device(name,2454000)==1
            d,r=example(k,a)
            assert release(k,a,d,r)['occupancy']['last']==r['occupancy']['first']
            for m in (dict(solver_faults=1),dict(parent='bad'),dict(code='bad'),dict(entropy_off=1000),
                      dict(parent_report='bad'),dict(seeds=[72,72])):
                reject(release,k,a,d,r|m)
            bad=deepcopy(r)
            bad['windows'][-1]['resets']=[1,3,2,2,2]
            reject(release,k,a,d,bad)
            for mode in ('cross','ppo'):
                if a<k+3 and mode=='cross':
                    reject(route,k,mode,a)
                    continue
                names,terms=route(k,mode,a)
                assert len(names)==len(set(earlier(x) for x in names))
                data={n:trial(n) for n in names}
                assert check_schedule(k,mode,a,data)==terms
                assert all(sum(v.values())==0 for v in terms.values())
                if mode=='cross':
                    for m in ('plain','tree'):
                        vals={n:i*i for i,n in enumerate(names)}
                        def get(x):
                            return sum(c*vals[n] for n,c in terms[x].items())
                        assert get(m+'_change')==get(m+'_level')-get(m+'_before')
                        assert get(m+'_change')==get(m+('_cool' if a==k+4 else '_gain'))-get('ppo_adjacent' if a==k+4 else 'ppo_open')
                data[name]['parent']='bad'
                reject(check_schedule,k,mode,a,data)


if __name__=='__main__':
    tests()
    print('official extension path, release, resets, 16 checkpoint labels and paired contrasts passed')

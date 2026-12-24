"""Disjoint labels for the additional 65k–69k trajectories and the official 60k–69k trajectory."""
from pathlib import Path
import sys

from five_banks import BANKS
from state_risk import digest

KINDS=('moreplain','moretree','moreflat','span')


def key(kind,age):
    assert kind in KINDS and age%1000==0 and (60000 if kind=='span' else 65000)<=age<=69000
    return kind+str(age//1000)


def parse(name):
    kind=name[:-2]
    age=int(name[-2:])*1000
    assert key(kind,age)==name
    return kind,age


def device(name,bank):
    k=list(BANKS).index(bank)
    if name.startswith(('span','adaptive')):
        return k%2
    return ((k-1)%2 if k else int('tree' in name or name.startswith(('moreflat','even'))))


def check_schedule(kind,age,v):
    key(kind,age)
    start=59000 if kind=='span' else 64000
    end=69000 if kind=='span' else 68000
    assert v['entropy_on']==min(age,end)-start and v['entropy_off']==max(0,age-end)


def source(root,name):
    kind,age=parse(name)
    if kind=='span':
        from span_transfer import lookup
        from span_restore import PARENT
        path,v=lookup(root,age)
        assert v['parent']==PARENT and v['total']['steps']==(age-59000)*8192*32
        start=59000
        extra=('total','seeds')
    elif kind=='moreflat':
        from wider_transfer import lookup
        from wider_plan import START,TABLE
        path,v=lookup(root,'flatplain',age)
        assert v['parent']==START and v['table']==TABLE and v['method']=='flatplain'
        start=64000
        extra=('table','ratio','training','initial')
    else:
        from more_transfer import lookup
        from more_plan import PARENTS
        m='grow'+kind[4:]
        path,v=lookup(root,m,age)
        assert v['method']==m and v['parent']==PARENTS[m]['actor']
        assert v['arm']==('tree' if kind=='moretree' else 'control')
        assert [item['at'] for item in v['changes']]==[i*32 for i in (2000,4000) if i<=age-64000]
        start=64000
        extra=('changes','training','initial')
    assert v['age']==age and path.name==f'model_{age}.pt' and not v['solver_faults']
    if start==64000:
        assert v['ticks']==(age-start)*32
    check_schedule(kind,age,v)
    return path,dict(sha=v['model']['sha'],release=digest(path.parent/'record.json'),
                     **{k:v[k] for k in ('age','parent','log','first','pilot','lr','entropy_on','entropy_off',*extra)})


def job(root,host,name,seed):
    assert host=='original' and seed in BANKS
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(name+t)).exists() for t in ('.json','-summary.json'))
    path,v=source(root,name)
    return folder,path,v['sha'],v['log'],BANKS[seed]


if __name__=='__main__':
    assert len(sys.argv)==5
    print(*job(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])))

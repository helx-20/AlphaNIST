from action_time import costs,RUNS,STEPS,check,name,load,Path,digest
from copy import deepcopy


def invalid(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('accepted invalid time record')


def synthetic(tag,s):
    f=Path(__file__).with_name(name(tag,s)+'.json')
    doc=load(f)
    return dict(stem=f.stem,proof=digest(f),log=doc['log'],model=doc['model'],parent=doc['parent'],
                rows=[dict(end=doc['age']-3000+i*1000,cumulative=2500*(i+1),collect=2200,learn=300) for i in range(4)],
                seconds=10000,collect=8800,learn=1200,training=[10100,10130])


def test():
    root=Path(__file__).parent
    parts=[]
    for seed in (74,76):
        a=synthetic('plain',seed)
        check(root,'plain',seed,a)
        for k,v in [('proof',''),('parent',''),('seconds',9988),('learn',300),('collect',300),
                    ('training',[10130,10100]),('training',[1,300]),('log',''),('model',{})]:
            invalid(check,root,'plain',seed,{**a,k:v})
        invalid(check,root,'sprint',seed,a)
        for i in range(4):
            x=deepcopy(a)
            x['rows'][i]['end']+=1000
            invalid(check,root,'plain',seed,x)
        parts.append({t:deepcopy(a) for t in RUNS})
    for i in (1,2):
        spans=costs(parts[:i])
        assert (spans[:,0]==i*10130/3600).all() and (spans[:,1]==i*20230/3600).all()
        assert (spans[:,4]==STEPS/10130).all()
    parts[-1]['warntail']['parent']='x'
    invalid(costs,parts)
    print('Timing spans, archived 76k and 80k parents, altered records and aggregate hours passed')


if __name__=='__main__':
    test()

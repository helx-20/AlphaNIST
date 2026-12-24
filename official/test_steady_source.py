"""No cooled label may enter a continuous extension or replace its declared parent."""
from steady_source import key,parse,device,release,TRAIN,ARMS
from steady_report import prior,refs,route,check_names
from reach_parent import phase,BANK
from reach_source import parse as earlier
from test_reach_parent import fake
from five_banks import BANKS


def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('wrong evidence was accepted')


def test():
    for bad in ['s76plain72','s76plain77','s76flat73','s75plain73','s72tree71','r73tree73','r77plain73','s076tree74']:
        reject(parse,bad)
    for k in (72,76,80,88):
        for m,arm in ARMS.items():
            p=fake(arm,k)
            first=phase(k)['first']
            parent=prior(k,m)
            assert (earlier if k==72 else parse)(parent)==(k-4,m,k)
            stage={parent:dict(age=k*1000,entropy_on=4000,entropy_off=0,sha=p['actor'])}
            for a in range(k+1,k+5):
                label=key(k,m,a)
                assert parse(label)==(k,m,a)
                assert [device(label,b) for b in BANKS]==[int(m=='tree'),0,1,0,1]
                assert label not in stage
                elapsed=(a-k)*1000
                rec=dict(stem=f'Search{arm.capitalize()}S{first}U4000',code=TRAIN,age=a*1000,
                         method=arm,bank=BANK,arm='tree' if m=='tree' else 'control',ticks=32*elapsed,
                         parent=p['actor'],entropy_on=elapsed,entropy_off=0,solver_faults=0,
                         model=dict(sha=str(a)*32),first=[['m'],['n']],initial=[],pilot='p',log='l',lr=.001,
                         training=[],changes=[{'at':t} for t in (64000,128000) if t<=32*elapsed])
                stage[label]=release(k,m,a,p,rec)
                group,names,rules=route(k,m,a)
                assert list(group)==[m] and names[0]==label
                assert set(refs(k,m,a,names))==set(names)-{label}
                assert all(sum(row.values())==0 for row in rules.values())
                r={n:stage[n] for n in names}
                check_names(k,m,a,r)
                for patch in [dict(parent='x'),dict(age=1000*(a+1)),dict(entropy_on=elapsed-1,entropy_off=1)]:
                    reject(release,k,m,a,p,dict(rec,**patch))
                    reject(check_names,k,m,a,{**r,label:dict(r[label],**patch)})
                reject(release,k,m,a,p,dict(rec,stem=rec['stem'].replace('U4000','U5000')))
                if a>=k+2:
                    reject(release,k,m,a,p,dict(rec,changes=[]))
                    reject(check_names,k,m,a,{**r,label:dict(r[label],first=[['m'],['changed']])})
    print('Continuous parent, elapsed entropy, transfer and comparison checks passed')


if __name__=='__main__':
    test()

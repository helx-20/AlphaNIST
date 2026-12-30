"""Check the 48 five-bank names, inherited data and exact window membership."""
from hashlib import sha256
import json
import numpy as np
from road_source import parse,key,release,AGES,ARMS,HERE,BANK,device
from road_panel import origin,at,CODES,match
from five_banks import BANKS
from test_road_build import entry
from road_build import original
from road_parent import phase


def reject(f,*args):
    try:
        f(*args)
    except (AssertionError,KeyError):
        return
    raise AssertionError('wrong input accepted')


def names():
    names=set()
    for m in ARMS:
        up=original(m)[0]['reach.json']
        for k in (100,104,108,112):
            data=entry(m,k,up)
            for a in AGES:
                if not k<a<=k+4:
                    reject(key,k,m,a)
                    continue
                name=key(k,m,a)
                assert parse(name)==(k,m,a) and name not in names
                assert [device(name,s) for s in BANKS]==[0,0,1,0,1]
                names.add(name)
                j=(a-k)*1000
                cfg=phase(k)
                demo=dict(stem=ARMS[m]+f"GrowplainS{cfg['first']}U4000",code='3'*40,bank=BANK,
                          method='growplain',age=a*1000,arm='control',parent=data['actor'],ticks=j*32,
                          solver_faults=0,entropy_off=0,entropy_on=j,changes=[dict(at=t) for t in (64000,128000) if t<=j*32],
                          first=[],initial=[],pilot='0'*64,model=dict(sha='a'*64),training=[],log='2'*64,lr=1.e-5)
                assert release(k,m,a,data,demo,demo['code'])['recovery']==(m!='plain')
                for f in ('method','code','stem','age','arm','parent','ticks','solver_faults','entropy_off','entropy_on'):
                    reject(release,k,m,a,data,dict(demo,**{f:'bad'}),demo['code'])
                reject(release,k,m,a,data,dict(demo,changes=[dict(at=32000)]),demo['code'])
            up=json.dumps(data).encode()
    assert len(names)==48
    for s in ('v104stepwise100','v116plain111','v108holdfour107','v112backdeep113','v104plain0101','v100stepwise100'):
        reject(parse,s)
    assert [origin(a) for a in (101,104,105,108,109,112,113,116)]==[100,100,104,104,108,108,112,112]
    assert all(at(a,m)[0] in names for a in AGES for m in CODES)
    reject(at,104,'M')


def parent_check():
    from road_panel import BASE,previous
    from copy import deepcopy
    for a in AGES:
        k=origin(a)
        base={BASE:dict(sha='genesis',age=84000)}
        prior=base.copy()
        train=base.copy()
        for code,tag in zip(CODES,ARMS,strict=True):
            old=(previous.at if k==100 else at)(k,code)[0]
            name=at(a,code)[0]
            from road_parent import law
            prior[old]=dict(sha=old,age=k*1000,dataset=tag,lr=1.e-5,changes=[dict(at=128000,sha=old+'R')],**law(tag))
            train[name]=dict(sha=name,age=a*1000,dataset=tag,pilot=name+'P',initial_risk=old+'R',initial_lr=1.e-5,
                             parent=old,entropy_on=(a-k)*1000,entropy_off=0,**law(tag))
        match(a,train,prior)
        for key in list(train)[1:]:
            for item in ('age','dataset','initial_risk','initial_lr','parent','copies','entropy_on','entropy_off'):
                bad=deepcopy(train)
                bad[key][item]='bad'
                reject(match,a,bad,prior)


if __name__=='__main__':
    names()
    parent_check()
    print('48 releases and 384 parent data checks passed')

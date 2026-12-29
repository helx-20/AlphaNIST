"""Check the ten checkpoint labels, parent pins and device assignment."""
from hashlib import sha256
import json
import numpy as np
from far_source import parse,key,release,AGES,ARMS,HERE,BANK,device
from far_panel import origin,at,CODES,match
from five_banks import BANKS
from test_far_build import entry
from far_build import original
from far_parent import phase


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
        for k in (92,96):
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
                assert release(k,m,a,data,demo,demo['code'])['recovery']==(m=='forcestay')
                for f in ('method','code','stem','age','arm','parent','ticks','solver_faults','entropy_off','entropy_on'):
                    reject(release,k,m,a,data,dict(demo,**{f:'bad'}),demo['code'])
                reject(release,k,m,a,data,dict(demo,changes=[dict(at=32000)]),demo['code'])
            up=json.dumps(data).encode()
    assert len(names)==10
    for s in ('j100forcefresh00','j100forcestay96','j92forcefresh91','j96forcestay92','j96forcefresh100','j100forcestay0100'):
        reject(parse,s)
    assert [origin(a) for a in AGES]==[92,96,96,96,96]
    assert all(at(a,m)[0] in names for m in ('C','CR') for a in AGES)
    print('10 labels, all 50 device choices, 110 altered records rejected')


if __name__=='__main__':
    names()

"""Require the common parent, separate fork builds and the original card pattern."""
from pathlib import Path
from renew_source import *
from five_banks import BANKS


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('accepted invalid source')


def main():
    p=json.loads((HERE/'reachgrowplain72.json').read_bytes())
    for m in ARMS:
        for a in range(73,77):
            label=key(72,m,a)
            assert parse(label)==(72,m,a)
            assert [device(label,t) for t in BANKS]==[0,0,1,0,1]
            n=(a-72)*1000
            item=dict(stem='Renew'+m.capitalize()+'S74U4000',rule=m,code=(PRICE_TRAIN if m=='price' else TRAIN),bank=BANK,
                      method='growtree',arm='tree',parent=p['actor'],age=1000*a,ticks=n*32,
                      entropy_on=n,entropy_off=0,solver_faults=0,limit=20,
                      changes=[{'at':t} for t in [64000,128000] if t<=n*32],
                      first=[],initial=[],pilot='',lr=0.,training=[],fit='',center='',actions=[],
                      model=dict(sha='X'),log='Y')
            assert release(72,m,a,p,item)['rule']==m
            wrong=TRAIN if m=='price' else PRICE_TRAIN
            reject(lambda:release(72,m,a,p,dict(item,code=wrong)))
            for k,v in dict(limit=21,rule='weighted',solver_faults=1,entropy_off=1000,parent='bad').items():
                reject(lambda:release(72,m,a,p,dict(item,**{k:v})))
    for x in ['n76head72','n76head77','n76plain76','n76duration076','s76plain73','n077head76']:
        reject(lambda:parse(x))
    print('three GP72 source identities, four open checkpoints and per-bank cards passed')


if __name__=='__main__':
    main()

"""Refuse to mix the terminal evaluation, its starting policy and other schedules."""
from pathlib import Path
import json
from five_banks import BANKS
from plateau_source import TRAIN,device,verify,parse


def reject(fn):
    try:
        fn()
    except (AssertionError,ValueError):
        return
    raise AssertionError('bad provenance accepted')


def run():
    for k in ('s84plain84','close84','close085','close73','close85a','close85\n','r85plain85'):
        reject(lambda:parse(k))
    assert parse('close85')==84
    assert [device('close85',b) for b in BANKS]==[0,0,1,0,1]
    reject(lambda:device('close85',1))
    parent=json.loads(Path(__file__).with_name('reachgrowplain80.json').read_bytes())
    info=dict(stem='SearchGrowplainS78U1000',code=TRAIN,age=81000,start=parent['actor'],
              method='growplain',table=parent['table'],initial=['first','second'],first=[[],[]],
              sha='e'*64,log='a'*64,audit='1'*64,pilot='c'*64)
    verify(80,parent,info)
    for k,v in [('sha',parent['actor']),('start','a'*64),('table','d'*64),('age',84000),
                ('method','growtree'),('code','a'*40),('stem','SearchGrowplainS78U4000'),
                ('pilot','incorrect'),('first',[])]:
        reject(lambda:verify(80,parent,dict(info,**{k:v})))
    print('finish model identity, age and cards checked')


if __name__=='__main__':
    run()

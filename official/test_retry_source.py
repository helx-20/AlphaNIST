"""Check the 76→77 boundary. Incorrect stems, stale records and an alternate origin must fail."""
from pathlib import Path
import json
from retry_source import key,parse,release,read,HERE,BANK,PARENT
from focus_panel import label,link_retry
from five_banks import BANKS
from retry_source import device


def reject(fn,*args):
    try:
        fn(*args)
    except (AssertionError,KeyError):
        return
    raise AssertionError((fn,args))


def test():
    orig=json.loads((HERE/'riskmeanParent76.json').read_bytes())
    sha=orig['actor']
    prev={'totals':{'f76riskmean76':{'sha':sha}}}
    cfg=json.loads((HERE/'sprintGate76.json').read_bytes())
    for k in range(73,77):
        raw=f'f76riskmean{k}'
        assert label('riskmean',k)==raw
        reject(parse,raw)
        reject(key,72,'riskmean',k)
    for a in range(77,81):
        n=label('riskmean',a)
        assert n==f'f80riskretry{a}' and parse(n)==(76,'riskmean',a)
        assert [device(n,b) for b in BANKS]==[0,0,1,0,1]
        reject(parse,f'f80riskmean{a}')
        reject(key,76,'riskretry',a)
        item={'parent':sha,'receipt':PARENT}
        link_retry(a,{n:item},prev)
        reject(link_retry,a,{n:item,f'f80riskmean{a}':item},prev)
        reject(link_retry,a,{n:dict(item,parent='0'*64)},prev)
        reject(link_retry,a,{n:dict(item,receipt='0'*64)},prev)
        reject(link_retry,a,{n:item},{'totals':{'f76riskmean76':{'sha':'1'*64}}})
        data=dict(stem='RenewRiskretryS76U4000',rule='price',limit=40,fit=cfg['scorer'],
                  bank=BANK,code='rev',arm='tree',method='growtree',parent=sha,age=a*1000,
                  ticks=(a-76)*32000,solver_faults=0,entropy_on=(a-76)*1000,entropy_off=0,
                  changes=[dict(at=x) for x in (64000,128000) if x<=(a-76)*32000],
                  model={'sha':'actor'},log='',first=[],initial=[],pilot='',lr=1.,training=[],center='',actions=[])
        assert release(a,orig,'rev',data,cfg)['parent']==sha
        for k,x in [('stem','RenewRiskmeanS76U4000'),('parent','bad'),('code','old'),('entropy_off',1)]:
            reject(release,a,orig,'rev',dict(data,**{k:x}),cfg)
    assert read(Path.cwd(),key(76,'riskmean',77),True)==('growtree',(77000,78000,79000,80000),PARENT)
    print('H: eight labels, unique parent and source, isolated replay 77–80')


if __name__=='__main__':
    test()

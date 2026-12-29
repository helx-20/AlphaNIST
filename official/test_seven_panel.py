"""Check the 48 five-bank names, inherited data and exact window membership."""
from hashlib import sha256
import json
import numpy as np
from seven_source import parse,key,release,AGES,ARMS,HERE,BANK,device
from seven_panel import origin,at,CODES,codes
from seven_stats import analyze,contrast,draw_by_task,ORDER,SEED
from five_banks import BANKS
from test_seven_build import entry
from seven_build import original
from seven_parent import phase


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
        for k in (88,92,96):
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
                assert release(k,m,a,data,demo,demo['code'])['recovery']==(m!='deepbag')
                for f in ('method','code','stem','age','arm','parent','ticks','solver_faults','entropy_off','entropy_on'):
                    reject(release,k,m,a,data,dict(demo,**{f:'bad'}),demo['code'])
                reject(release,k,m,a,data,dict(demo,changes=[dict(at=32000)]),demo['code'])
            up=json.dumps(data).encode()
    assert len(names)==48
    for s in ('q100holdfour00','q100deepbag96','q92backmild91','q96holdfour92','q96backdeep100','q100deepbag0100'):
        reject(parse,s)
    assert [origin(a) for a in (89,92,93,96,97,100)]==[88,88,92,92,96,96]
    assert all(at(a,m)[0] in names for a in AGES for m in CODES)
    assert ('P',93) not in ORDER and ('MR',95) not in ORDER and ('M',96) in ORDER
    reject(at,93,'M')


def test():
    names()
    x=np.zeros((3,75))
    def put(row,m,a):
        x[row,ORDER.index((m,a))]=12
    put(0,'F',94)
    put(1,'DR',100)
    put(2,'P',96)
    d=contrast(x)
    np.testing.assert_array_equal(d['F_DR_all'],[1,-1,0])
    np.testing.assert_array_equal(d['F_DR_change'],[0,-3,0])
    np.testing.assert_array_equal(d['DR_MR_all'],[0,1.5,0])
    np.testing.assert_array_equal(d['F_P_all'],np.zeros(3))
    assert all(v[2]==0 for v in d.values())
    rng=np.random.default_rng(338)
    slots=rng.integers(0,29,(5,5,64))
    y=rng.integers(0,3,slots.shape+(75,),dtype=np.int8)
    a=analyze(y,slots,300)
    assert a['family']==36 and len(a['items'])==36 and a['seed']==970100
    t=np.array(a['transfers']['F_DR'][89])
    f=y[...,ORDER.index(('F',89))]
    dr=y[...,ORDER.index(('DR',89))]
    assert t[2,0]==np.sum((f==0)&(dr==2)) and t[0,1]==np.sum((dr==0)&(f==1))
    assert len(a['transfers']['DR_MR'])==9 and len(a['transfers']['A_F'])==12
    for w in ('late','all','change'):
        out=a['items']['A_D_'+w]['pp']
        z=[(y[...,ORDER.index(('A',i))]==0).mean()-(y[...,ORDER.index(('D',i))]==0).mean() for i in AGES]
        val=dict(all=np.mean(z),late=np.mean(z[-4:]),change=np.mean(z[-4:])-np.mean(z[:4]))
        np.testing.assert_allclose(out,val[w]*100,atol=1.e-12)
    print('48 names, 75 inputs, 36 contrasts, two window definitions and transition cells passed')


if __name__=='__main__':
    test()

"""Integrated control protocol, exact fit reuse, and corrupted claims/files."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json,tempfile
from pathlib import Path
import numpy as np
from future_note import render,validate,CODE,NEW,MODEL,CENTER,INDEX
from future_stats import describe
from control_fit import WIDTH,PENALTY,CUTOFF
from test_future_stats import fixture


def emit(folder):
    data,_=fixture()
    lock={'weighted':.25,'constant':.4}
    sig={}
    for stage,(i,n) in INDEX.items():
        pilot=stage=='pilot'
        records=[]
        for k in range(i,i+n):
            for j in (0,1):
                label=str(2*k+j)
                r=dict(index=k,rank=j,file=label,rng=label,reference=9,births=28,copies=1,all_pairs=2)
                if pilot or k<26196:
                    r.update(rows=400,gap=1.e-7,trace_checks=[[1.e-7,8.e-7]] if pilot else [])
                if pilot or k>=26196:
                    r['steps']=36.+j
                records.append(r)
        fit=dict(**lock,steps=400*min(192,2*n),beta=[.4]*WIDTH,rows=WIDTH,used=WIDTH,one_step=.25,
                 loss=-.19,constant_loss=-.16,ridge=PENALTY,cutoff=CUTOFF)
        h=dict(rows=WIDTH,used=WIDTH,constant=[.2]*8,loss=[-.1]*8,coef=[[.1]*8]*WIDTH,mass=34.,
               ridge=PENALTY,cutoff=CUTOFF)
        fit=dict(state=fit,noise=h)
        z=dict(prior=sig,mode=stage,count=n,version=CODE,actual=NEW,refit=MODEL,center=dict(sha=CENTER),
               window=[352,416],ref=256,cap=32,end=768,records=records,max_contraction=1.e-7,fit=fit,
               proofs=[1] if pilot else [],max_gap=1.e-6 if pilot else None)
        if stage!='fit':
            z['held']=describe(data[:4] if pilot else data,not pilot)
        b=json.dumps(z,allow_nan=False).encode()
        sig[stage]=sha256(b).hexdigest()
        (folder/f'future76{stage}.json').write_bytes(b)


def test(folder):
    emit(folder)
    q=StringIO()
    with redirect_stdout(q):
        render(*validate(folder))
    text=q.getvalue()
    assert 'BH1−B1' in text and 'B1−B0' in text and '32 项' in text and '拟合' in text
    path=folder/'future76formal.json'
    base=path.read_bytes()
    for i in range(15):
        x=json.loads(base)
        y=x['held']
        if i==0:
            x['prior']['fit']='b'*64
        elif i==1:
            x['fit']['state']['beta'][0]=.9
        elif i==2:
            x['records'][192]['steps']+=1.
        elif i==3:
            y['stats']['values']['B1-N1']['raw']['joint'][1]-=.02
        elif i==4:
            y['stats']['passed']=not y['stats']['passed']
        elif i==5:
            y['measure'][0][11]+=10.
        elif i==6:
            x['records'][200]['rng']=x['records'][5]['rng']
        elif i==7:
            x['records'][190]['gap']=1.e-8
        elif i==8:
            y['stats']['seed']+=1
        elif i==9:
            y['components']['delta_H'][0][1]+=.1
        elif i==10:
            y['energy']['ref']['observed']*=.95
        elif i==11:
            x['fit']['noise']['coef'][7][1]=.25
        elif i==12:
            y['stats']['combined']=not y['stats']['combined']
        elif i==13:
            y['cross']['pair'][0]+=.1
        else:
            x['max_contraction']=.001
        path.write_bytes(json.dumps(x).encode())
        try:
            validate(folder)
        except AssertionError:
            continue
        raise AssertionError(i)
    path.write_bytes(base)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        test(Path(d))
    print('Innovation control: training lock, 32 intervals, report and 15 corrupted claims verified')

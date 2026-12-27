from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import json
import os
from hermite_runtime import FIRST,SECOND,THIRD,PILOT,CODE,POLICY,CENTER,SEED,FITTED,MODEL,split
from hermite_run import cohort,combine
from hermite_fit import fit
from hermite_io import partition,report_fit,training,keys,sealed,source,touch,save
from hermite_path import LABELS
from test_hermite_fit import synthetic


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('source mismatch missed')


def exercise(out):
    items=[]
    for i in range(PILOT,PILOT+4):
        for j in (0,1):
            items.append(dict(role='pilot',index=i,rank=j,file='a',sha='b',initial=str(i),rng=str(j),
                              rows=dict(reference=dict(sha=f'{i}-{j}',rows=94,paths=12)),new=i))
    digest=save(out/'inputs.json',dict(mode='pilot',version=CODE,policy=POLICY,center=CENTER,records=items))
    sig,pop=source(out,True)
    assert sig==digest and list(pop)==[(i,r) for i in range(PILOT,PILOT+4) for r in (0,1)]
    reject(lambda:source(out,False))
    for i,j in keys(True,'train')+keys(True,'select'):
        m=dict(index=i,rank=j,rows=94,sha=f'{i}-{j}',energy=1.,projection=0.,replay=0.,role=partition(i,True))
        save(out/f'label-{i}-{j}.pt',dict(inputs=sig,rows=synthetic(94),meta=m,sigma=torch.ones(8)))
    a,t,s=combine(out,True,sig,pop,'train','cpu')
    b,v,_=combine(out,True,sig,pop,'select','cpu')
    assert a.shape==(376,LABELS) and b.shape==(188,LABELS)
    z=fit(a,b,s,4.,epochs=1)
    pin=save(out/'net.pt',dict(pilot=True,inputs=sig,policy=POLICY,fit=z,files=t+v))
    assert pin==training(out,True,sig)[0]
    cal=[dict(index=i,rank=j,replay=0.,sum=[[4.,-1.,2.,.01],[5.,3.,4.,.2]]) for i,j in keys(True,'calibrate')]
    r=dict(inputs=sig,weights=pin,pilot=True,policy=POLICY,version=CODE,center=CENTER,risk_head=FITTED,fork_head=MODEL,
           training=report_fit(z),preparation=t+v,calibration=cal,alpha=-.5)
    h=save(out/'lock.json',r)
    assert sealed(out,True,sig)[0]==h
    reject(lambda:sealed(out,True,'0'*64))
    r['alpha']=.5
    (out/'lock.json').write_text(json.dumps(r))
    reject(lambda:sealed(out,True,sig))


def main():
    os.environ['HERMITE_CODE']='1'*64
    assert SECOND-FIRST==THIRD-SECOND==96
    assert len(keys(False,'train'))==128 and len(keys(False,'select'))==32 and len(keys(False,'calibrate'))==32
    for tag,base,size in [('prepare',FIRST,80),('test',SECOND,192)]:
        for m in range(1,9):
            got=[v for j in range(m) for v in cohort(False,tag,j,m)]
            assert sorted(got)==list(range(base,base+size))
    reject(lambda:split(THIRD+96))
    reject(lambda:partition(PILOT,False))
    reject(lambda:partition(SECOND,True))
    with TemporaryDirectory() as d:
        out=Path(d)
        touch(out)
        exercise(out)
        os.environ['HERMITE_CODE']='2'*64
        reject(lambda:touch(out))


if __name__=='__main__':
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    main()
    print('HERMITE_IO_OK')

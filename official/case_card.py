"""One review record per original failure. All coordinates and velocity ratios are diagnostic."""
from pathlib import Path
from collections import Counter
import sys,hashlib,json
import numpy as np
import torch
from case_check import joined,SEEDS,KEY
from case_original import collect,digest,win
from case_pads import geometry,accuracy,pose,gripper
HOME=Path(__file__).resolve().parent


def value(x):
    if isinstance(x,np.ndarray):
        return [value(u) for u in x]
    if isinstance(x,dict):
        return {k:value(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return [value(u) for u in x]
    if isinstance(x,(np.bool_,bool)):
        return bool(x)
    if isinstance(x,(np.integer,int)):
        return int(x)
    if isinstance(x,(np.floating,float)):
        return float(x)
    return x


def frame(x,aux):
    return dict(rad=np.linalg.norm(x[:2])*1000,z=x[2]*1000,tilt=x[3]*1000,
        yaw=x[6],force=x[7],grip=np.linalg.norm(x[8:11])*1000,width=x[11]*2000,root=x[12:15]*1000,
        speed=np.abs(aux[:7]).max(),joint=np.abs(aux[:7]).argmax()+1,closed=aux[14]<0)


def distance(p):
    return np.maximum.reduce((p[:,0]/.0025,p[:,1]/.001,p[:,2]/.025))


def borders(u):
    return [s for x,y,s in zip(np.r_[u,-u],(1.,.675,1.,0.,.675,.05),
                  ('x+','y+','z+','x-','y-','z-'),strict=True) if x>np.float32(y)]


def trace(v,j):
    b,e=v['b'][j],v['e'][j]
    x=v['x'][b:e+1]
    t=v['pos'][b:e+1]
    u=v['aux'][b:e+1]
    m=len(x)
    last=frame(x[-1],u[-1])
    q=distance(t)
    assert q.min()>=0 and np.array_equal(q<1,win(t))
    closest=q.argmin()
    cross=borders(x[-1,12:15])
    assert bool(cross)==v['y'][j,2]
    over=np.where(x[:,7]>5)[0]
    need=np.flatnonzero((t[:,0]<.0025)&(t[:,2]<.025))
    move=np.linalg.norm(np.diff(x[:,12:15],axis=0),axis=1)
    return dict(code=v['code'][j],length=m,flags=v['y'][j],end=last,first=frame(x[0],u[0]),
                prev=None if m==1 else frame(x[-2],u[-2]),border=cross,
                align_total=len(need),first_aligned=None if not len(need) else need[0]+1,
                min_step=closest+1,min_goal=q.min(),best=frame(x[closest],u[closest]),
                root_range=[x[:,12:15].min(0)*1000,x[:,12:15].max(0)*1000],
                force_max=x[:,7].max(),first5=None if not len(over) else over[0]+1,
                peak_jump=move.max(initial=0)*1000,
                speed_max=np.abs(u[:,:7]).max(),min_grip=np.linalg.norm(x[:,8:11],axis=1).min()*1000,
                last10=np.ptp(x[-10:,12:15].astype(float),axis=0)*1000)


def short_control(o,j):
    assert o['n'][j]==1
    return dict(force=o['x'][j,7],speed=np.abs(o['aux'][j,:7]).max(),flags=o['y'][j])


def original(z):
    a=z['a']
    g=z['slotid']
    runs=z['n']
    seen=np.bincount(g[(a==0).any(-1)],minlength=40960)
    ids=np.unique(g[seen[g]==0])
    f=HOME/'caseHistory119.json'
    old=json.loads(f.read_bytes())
    assert len(ids)==len(old['rows'])==13
    cases={}
    indices=np.argwhere(a[...,6]>0)
    names={k:j+1 for j,k in enumerate(np.unique(g[a[...,6]>0]))}
    for num,key in enumerate(indices,1):
        b,i,j=key
        idx=(b,i,j)
        k=g[idx]
        same=g==k
        at=a[idx]
        y=a[same]
        p=z['p'][idx]
        s=None
        prior_won=False
        if not seen[k]:
            s=int(np.where(ids==k)[0][0])+1
            o=old['rows'][s-1]
            assert (o['bank'],o['attempts'],o['task'],o['tag'])==(b+1,len(y),j//512,z['tag'][idx])
            prior_won=o['history']['outcomes'][0]>0
        witness=next((i for i,o in enumerate([(y[:,6]==0).any(),(y[:,:7]==0).any(),
                            (y[:,7:]==0).any(),prior_won,True]) if o),None)
        cases[idx]=dict(number=num,bank=b+1,anon=names[k],task=j//512,tag=z['tag'][idx],
                        ready=win(p),pose_mm=p*1000,code=at[6],length=runs[idx][6],flags=z['y'][idx][6],
                        other_cases=len(y),other_won=(y[:,6]==0).sum(),other_won_same_attempt=(at==0).sum(),
                        won_total=(y==0).sum(),witness=witness,rare=s,original_noise=[at[13],runs[idx][13]],
                        hist=np.bincount(y.ravel(),minlength=5))
    assert len(cases)==396 and len(names)==314
    assert [sum(v['witness']==i for v in cases.values()) for i in range(5)]==[292,55,4,8,37]
    return cases


def review(root,lab,count):
    assert count in (1,5)
    z,proof=collect(root)
    cases=original(z)
    ge=geometry(lab)
    rows=[]
    errors=[]
    check=[]
    for b,seed in enumerate(SEEDS[:count]):
        catalog=torch.load(root/'fiveBanks'/str(seed)/'bank.pt',map_location='cpu',weights_only=True)
        s=catalog['state'].numpy()
        c=catalog['cells'].numpy()
        for i,(old,obj,cert) in enumerate(joined(root,seed)):
            check+=cert
            v=obj['policy']
            o,h=obj['open'],obj['close']
            slot=z['slot'][b,i]
            np.testing.assert_array_equal(slot,old['slots'])
            np.testing.assert_array_equal(z['n'][b,i,:,6],old['length'])
            np.testing.assert_array_equal(z['y'][b,i,:,6],old['outcome'])
            p,_=gripper(s[slot],c[slot]%5,ge[0])
            errors.append(float(np.max(np.abs(p-v['start'][:,6:9]*1000))))
            assert errors[-1]<.03
            for j in np.flatnonzero(z['a'][b,i,:,6]>0):
                m=slot[j]
                r=cases[b,i,j]
                y=v['start'][j]
                r.update(tape=trace(v,j),opened=short_control(o,j),closed=short_control(h,j),
                         start_yaw=y[5],grip0=np.linalg.norm(y[6:9])*1000,width0=y[9]*2000,
                         root0=y[10:]*1000,pad=pose(s[m],c[m]%5,ge),
                         exact=bool(r['length']==v['n'][j] and np.array_equal(r['flags'],v['y'][j])))
                rows.append(value(r))
    if count==5:
        assert len(rows)==396
        report=json.loads((HOME/'caseReview119.json').read_bytes())
        assert report['proof']==check
        assert sum(v['exact'] for v in rows)==sum(v['same_failure'] for v in report['rows'])
    assert [v['number'] for v in rows]==list(range(1,len(rows)+1))
    return dict(proof=proof,replay=check,grip_error_mm=max(errors),items=rows)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(review(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])),sort_keys=True,allow_nan=False))

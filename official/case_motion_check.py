"""Validate all pre-reset trajectories; separately expose controls for training and evaluation."""
import json,sys,torch
import numpy as np
from pathlib import Path
from case_motion import ARMS,MODES,STEPS,STREAMS,KEYS,INITIAL,SAFE,COLS,AUX,LANES,EVAL,READER,lists,digest
from pose_check import metrics,safety
from case_pads import geometry,gripper

SCAN='6e0349b663877e3ee5395213a56195a71ace40fce21f97c1e543b652ec281713'


def validate(row,k,order,i,m,arm,s,c,slots,used,u):
    assert (row['group'],row['order'],row['index'],row['mode'],row['arm'])==(k,order,i,m,arm)
    np.testing.assert_array_equal(slots,row['slot'].numpy())
    np.testing.assert_array_equal(used,row['used'].numpy())
    y,p,x,sp,lim,q,n=[row[z].numpy() for z in ('y','start','path','speed','limit','q','length')]
    assert y.shape==(LANES,len(KEYS)) and y.dtype==np.bool_ and not y[:,-1].any() and not y[:,0].any()
    assert n.shape==(LANES,) and n.dtype==np.int64 and n.min()>0 and n.max()<=STEPS
    assert p.shape==(LANES,len(INITIAL)) and x.shape==(n.sum(),len(COLS)) and sp.shape==(len(x),)
    assert lim.shape==(LANES,7) and q.shape==(LANES,9)
    assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in (p,x,sp,lim,q))
    assert (lim>0).all() and (sp>=0).all() and (y.any(1)|(n==STEPS)).all()
    end=n.cumsum()-1
    begin=end+1-n
    bit=np.column_stack((sp>1,safety(x,metrics(x))))
    np.testing.assert_array_equal(bit[end],y[:,1:5])
    assert bit.any(1).sum()==y.any(1).sum()
    expected=s[slots].copy()
    if arm=='raised':
        expected[:,13:20]=SAFE
    np.testing.assert_array_equal(expected[:,13:22],q)
    np.testing.assert_allclose(p[:,10:13],s[slots,59:62],atol=2.e-5,rtol=0.)
    np.testing.assert_allclose(p[:,9],s[slots,20:22].mean(1),atol=1.e-7,rtol=0.)
    guess,_=gripper(expected,c[slots]%5,u)
    gap=float(np.max(np.abs(guess-p[:,6:9]*1000)))
    assert gap<.03,gap
    return dict(p=p,flags=y,check=gap,limit=lim,x=x,b=begin,e=end,n=n)


def verify(root,lab,phase,ver):
    assert phase in ('pilot','formal') and len(ver)==1 and ver.islower()
    f=root/'case119motion'/(phase+ver+'.pt')
    sha=digest(f)
    label=f'five-motion119{phase}{ver}-8741'
    log=Path(label+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {label} 0')==lines.count(f'MECH_FINISH {label} {sha}')==1
    a=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
    assert a['collector']==SCAN and a['phase']==phase and a['eval']==EVAL and a['reader']==READER
    assert (a['initial'],a['cols'],a['flags'],a['aux'],a['safe'])==tuple(map(list,(INITIAL,COLS,KEYS,AUX,SAFE)))
    assert lines.count(f"MECH_SAVED {phase} {len(a['rows'])} {sha}")==1
    assert len(a['rows'])==(8 if phase=='pilot' else 588)
    assert a['steps']==STEPS
    off,body=geometry(lab)
    j=0
    checks=[]
    proof=[]
    data=[]
    for k,h,b,plans in lists(root,phase):
        assert a['banks'][k]==h
        s,c=b['state'].numpy(),b['cells'].numpy()
        for order,i,slots,use in plans:
            if not k and order!=STREAMS[0]:
                continue
            if phase=='pilot' and k not in (0,1):
                continue
            for m in MODES:
                group=[]
                for arm in ARMS:
                    obs=validate(a['rows'][j],k,order,i,m,arm,s,c,slots,use,off)
                    j+=1
                    if group:
                        np.testing.assert_array_equal(obs['limit'],group[0]['limit'])
                        cols=[0,1,2,9,10,11,12]
                        np.testing.assert_array_equal(obs['p'][:,cols],group[0]['p'][:,cols])
                    checks.append(f"MOTION_BATCH {k} {order} {i} {m} {arm} {int(use.sum())} {obs['flags'][use].sum(0).tolist()}")
                    group.append(obs)
                proof.append([max(v['check'] for v in group),
                              max(float(np.abs(v['p'][:,3:6]-group[0]['p'][:,3:6]).max()) for v in group),
                              float(group[1]['p'][:,8].min())])
                data.append((k,order,i,m,slots,use,group))
    assert assertions(a,lines,j,proof,checks)
    return data,dict(source=sha,log=digest(log),scan=SCAN,phase=phase,banks=a['banks'],length=j,
                     max_error=np.max(proof,0)[:2].tolist())


def assertions(a,lines,j,proof,checks):
    assert j==len(a['rows']) and len(a['banks'])==6
    assert sorted(checks)==sorted(t for t in lines if t.startswith('MOTION_BATCH '))
    assert np.max(proof,0)[1]<1.e-4
    return True


if __name__=='__main__':
    torch.set_num_threads(2)
    data,cert=verify(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
    print(json.dumps(cert,allow_nan=False,sort_keys=True))

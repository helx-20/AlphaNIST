"""Require a matched lane, gripper state, fixture, object and action; vary only the seven joint positions."""
from pathlib import Path
import sys,torch,json
import numpy as np
from case_lift import ARMS,MODES,SAFE,COLS,KEYS,INITIAL,AUX,EVAL,READER,LANES,SEEDS,lists,digest
from pose_check import metrics,safety
from case_pads import geometry,gripper
from case_train_check import read

SCAN='96e0944306bff3e4e73505013c551a64faf97f4152fe3391fa43072c1f5004e4'
HOME=Path(__file__).resolve().parent


def validate(row,k,order,i,m,arm,s,c,slots,used,u):
    assert (row['group'],row['order'],row['index'],row['mode'],row['arm'])==(k,order,i,m,arm)
    np.testing.assert_array_equal(slots,row['slot'].numpy())
    np.testing.assert_array_equal(used,row['used'].numpy())
    y,p,x,a,lim,q=[row[z].numpy() for z in ('y','start','post','aux','limit','q')]
    assert y.shape==(LANES,len(KEYS)) and y.dtype==np.bool_ and not y[:,-1].any() and not y[:,0].any()
    assert p.shape==(LANES,len(INITIAL)) and x.shape==(LANES,len(COLS))
    assert a.shape==(LANES,len(AUX)) and lim.shape==(LANES,7) and q.shape==(LANES,9)
    assert (a[:,7:14]==0).all() and (a[:,14]==(1 if m=='open' else -1)).all()
    assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in (p,x,a,lim,q)) and (lim>0).all()
    np.testing.assert_array_equal(safety(x,metrics(x)),y[:,2:5])
    np.testing.assert_array_equal((np.abs(a[:,:7])>1).any(1),y[:,1])
    expected=s[slots].copy()
    if arm=='raised':
        expected[:,13:20]=SAFE
    np.testing.assert_array_equal(expected[:,13:22],q)
    np.testing.assert_allclose(p[:,10:13],s[slots,59:62],atol=2.e-5,rtol=0.)
    np.testing.assert_allclose(p[:,9],s[slots,20:22].mean(1),atol=1.e-7,rtol=0.)
    guess,_=gripper(expected,c[slots]%5,u)
    gap=float(np.max(np.abs(guess-p[:,6:9]*1000)))
    assert gap<.03,gap
    return dict(p=p,force=x[:,7],flags=y,check=gap,act=a[:,7:],limit=lim,post=x,vel=a[:,:7])


def verify(root,lab,phase,ver):
    assert phase in ('pilot','formal') and len(ver)==1 and ver.islower()
    f=root/'case119lift'/(phase+ver+'.pt')
    sha=digest(f)
    label=f'five-lift119{phase}{ver}-8741'
    log=Path(label+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {label} 0')==lines.count(f'MECH_FINISH {label} {sha}')==1
    a=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
    assert a['collector']==SCAN and a['phase']==phase and a['eval']==EVAL and a['reader']==READER
    assert (a['initial'],a['cols'],a['flags'],a['aux'],a['safe'])==tuple(map(list,(INITIAL,COLS,KEYS,AUX,SAFE)))
    assert lines.count(f"MECH_SAVED {phase} {len(a['rows'])} {sha}")==1
    assert len(a['rows'])==(42 if phase=='pilot' else 1524)
    off,body=geometry(lab)
    j=0
    checks=[]
    proof=[]
    data=[]
    for k,h,b,plans in lists(root,phase):
        assert a['banks'][k]==h
        s,c=b['state'].numpy(),b['cells'].numpy()
        for order,i,slots,use in plans:
            for m in MODES:
                group=[]
                for arm in ARMS:
                    obs=validate(a['rows'][j],k,order,i,m,arm,s,c,slots,use,off)
                    j+=1
                    if group:
                        np.testing.assert_array_equal(obs['limit'],group[0]['limit'])
                        np.testing.assert_array_equal(obs['act'],group[0]['act'])
                        cols=[0,1,2,9,10,11,12]
                        np.testing.assert_array_equal(obs['p'][:,cols],group[0]['p'][:,cols])
                    checks.append(f"LIFT_BATCH {k} {order} {i} {m} {arm} {int(use.sum())} {obs['flags'][use].sum(0).tolist()}")
                    group.append(obs)
                proof.append([max(v['check'] for v in group),
                              max(float(np.abs(v['p'][:,3:6]-group[0]['p'][:,3:6]).max()) for v in group),
                              float(np.abs(group[0]['p'][:,6:9]-group[-1]['p'][:,6:9]).max())])
                data.append((k,order,i,m,slots,use,group))
    assert assertions(a,lines,j,proof,checks)
    return data,dict(source=sha,log=digest(log),scan=SCAN,phase=phase,banks=a['banks'],length=j,
                     max_error=np.max(proof,0).tolist())


def assertions(a,lines,j,proof,checks):
    assert j==len(a['rows']) and len(a['banks'])==6
    assert sorted(checks)==sorted(t for t in lines if t.startswith('LIFT_BATCH '))
    assert np.max(proof,0)[1]<1.e-4 and np.max(proof,0)[2]<1.e-5
    return True


if __name__=='__main__':
    torch.set_num_threads(2)
    data,cert=verify(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
    print(json.dumps(cert,allow_nan=False,sort_keys=True))

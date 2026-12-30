"""Rebuild the R12 experiment from the archived 72-value state and unmodified evaluation flags."""
from pathlib import Path
import json,sys,hashlib
import torch
import numpy as np
from cylinder_probe import (PLAN,EASE,BASE,DESIGN,EVAL,OBSERVER,GUARD,MODEL,KEY,READER,KEYS,INITIAL,
                            AUX,COLS,BLOCK,CHECK,KINEMATICS,methods,digest,setup,SAFE,SL,EXAMPLE)
from ease_check import verify_material,geometry,gripper,metrics,safety,batches
from case_original import classify,collect
from case_card import original,value
from case_lift import SEEDS
from cylinder_stats import summarize

SCAN='d2fb00e5b8c467a901d3b715663fcd1b8ebe0a1d814e9c9ecc18baf3a99e8614'
EDGE='51be12883a42a17dd207f0f46cdc259e05293609122bd52a3f0d32c838637cc1'


def check(v,expected,u,limit,mode):
    x=v['path'].numpy()
    aux=v['aux'].numpy()
    n=v['length'].numpy()
    y=v['y'].numpy()
    com=v['com'].numpy()
    assert n.shape==(BLOCK,) and y.shape==(BLOCK,6) and not y[:,0].any()
    code=classify(y[:,1:],n)
    assert x.shape==(n.sum(),len(COLS)) and aux.shape==(len(x),len(AUX)) and com.shape==(len(x),9)
    for z in (x,aux,com,v['start'].numpy(),v['q'].numpy(),v['limit'].numpy()):
        assert z.dtype==np.float32 and np.isfinite(z).all()
    assert torch.equal(v['q'],expected[:,13:22]) and np.array_equal(v['limit'].numpy(),limit[SL])
    verify_material(v['friction'])
    s=expected.numpy()
    first=v['start'].numpy()
    assert first.shape==(BLOCK,len(INITIAL))
    np.testing.assert_allclose(first[:,10:13],s[:,59:62],atol=2.e-5,rtol=0.)
    np.testing.assert_allclose(first[:,9],s[:,20:22].mean(1),atol=1.e-7,rtol=0.)
    grip=gripper(s,np.full(BLOCK,3,int),u)[0]
    np.testing.assert_allclose(first[:,6:9]*1000,grip,atol=.03,rtol=0.)
    flags=np.column_stack([(np.abs(aux[:,:7])>1).any(1),safety(x,metrics(x))])
    np.testing.assert_array_equal(flags[n.cumsum()-1],y[:,1:5])
    assert flags.any(1).sum()==y[:,1:5].any(1).sum()
    if mode=='policy':
        from guard import execute,limits
        assert v['mu'].shape==v['eps'].shape==(len(x),8)
        assert v['scale'].shape==(8,) and (v['scale']>0).all()
        np.testing.assert_allclose(v['bound'].numpy(),limits('cpu',.9).numpy(),rtol=2.e-7,atol=0)
        act=execute(v['mu']+v['eps']*v['scale'],v['bound']).numpy()
        np.testing.assert_allclose(aux[:,7:],act,atol=3.e-6,rtol=1.e-6)
        assert len(v['noise'])==64 and v['scale'].isfinite().all()
    else:
        assert (aux[:,7:14]==0).all() and (aux[:,14]==(1 if mode.endswith('open') else -1)).all()
    return summarize(dict(path=x,com=com,start=first),n,y,code)


def inspect(root,lab,phase,ver,gpu):
    assert phase in ('pilot','formal') and gpu in ('0','1') and len(ver)==1 and ver.islower()
    assert digest(BASE/'ease_replay.py')==EASE and digest(BASE/'follow_replay.py')==OBSERVER
    assert digest(BASE/'guard.py')==GUARD and digest(BASE/'case_replay.py')==READER
    assert digest(BASE/'cylinder_probe.py')==SCAN and digest(BASE/'CYLINDER_PLAN_CN.md')==PLAN
    assert digest(BASE/'evaluate.py')==EVAL and digest(root/'sevenScale97'/KEY/'model_100000.pt')==MODEL
    assert digest(BASE/'caseEdge119.json')==EDGE
    edge=json.loads((BASE/'caseEdge119.json').read_bytes())
    assert edge['table']['high'][2]==0 and edge['table']['low'][0]<-200
    b,sig,slots=setup(root)
    z,_=collect(root)
    item=original(z)[EXAMPLE]
    assert (item['number'],item['length'],item['task'],item['rare'],item['code'])==(179,168,3,12,2)
    assert int(slots[EXAMPLE[-1]])+8192*EXAMPLE[0]==z['slotid'][EXAMPLE]
    path=root/'case120cylinder'/(phase+ver+'.pt')
    with path.open('rb') as f:
        h=hashlib.file_digest(f,'sha256').hexdigest()
    stem=f'five-cylinder120{phase}{ver}-8741'
    log=Path(stem+'.log')
    lines=log.read_text(errors='replace').splitlines()
    count=len(methods(phase))
    for l in [f'EVAL_VERIFIED {stem} {gpu}',f'MECH_FINISH {stem} {h}',f'MECH_SAVED {phase} {count} {h}']:
        assert lines.count(l)==1
    assert lines.count('CYLINDER_DATA '+KINEMATICS)==count
    a=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
    assert a['collector']==SCAN and (a['eval'],a['reader'],a['guard'])==(EVAL,READER,GUARD)
    assert a['observer']==OBSERVER and a['model']==MODEL and a['design']==DESIGN and a['phase']==phase
    assert (a['case'],a['plan'],a['ease'],a['data'])==(CHECK,PLAN,EASE,KINEMATICS)
    assert a['flags']==list(KEYS) and a['initial']==list(INITIAL) and a['cols']==list(COLS) and a['aux']==list(AUX)
    assert len(a['rows'])==count and a['source']==sig and torch.equal(a['slots'],slots)
    _,t,_=next(batches(root,SEEDS[EXAMPLE[0]],'policy'))
    limit=t['limit']
    u=geometry(lab)[0]
    rec=b['state'][slots[SL]]
    assert rec.shape==(BLOCK,72) and torch.equal(rec,rec[:1].expand_as(rec)) and (rec[:,66:]==0).all()
    calls=[]
    stats={}
    for mode,v in zip(methods(phase),a['rows'],strict=True):
        assert v['mode']==mode and v['draw']==(120972 if phase=='formal' else 120971)
        real=rec.clone()
        if mode.startswith('raised'):
            real[:,13:20]=torch.tensor(SAFE)
        stats[mode]=check(v,real,u,limit,mode)
        calls.append(f"CYLINDER_BATCH {mode} {len(v['path'])} {v['y'].sum(0).tolist()}")
    assert calls==[l for l in lines if l.startswith('CYLINDER_BATCH ')]
    proof=dict(model=MODEL,plan=PLAN,data=KINEMATICS,collector=SCAN,archive=h,device=int(gpu),phase=phase,
               eval=EVAL,guard=GUARD,observer=OBSERVER,design=DESIGN,ease=EASE,edge=EDGE,case=CHECK,
               bank=sig,noise=a['rows'][-1].get('noise'),log=digest(log),
               algorithm=digest(BASE/'cylinder_stats.py'),checker=digest(Path(__file__)))
    return value(dict(rows=stats,proof=proof))


if __name__=='__main__':
    torch.set_num_threads(2)
    obj=inspect(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6])
    with Path(sys.argv[6]).open('x') as f:
        json.dump(obj,f,separators=(',',':'),allow_nan=False,sort_keys=True)
        f.write('\n')
    for k,t in obj['rows'].items():
        print(k,t['counts'],t['negative'],t['gap'],t['cross_tick'],t['within'],t['small'],t['over20'])

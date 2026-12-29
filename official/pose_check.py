"""Audit replay identity and the physical flags before accepting any diagnosis."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from pose_replay import COLS,KEY,SEEDS,BOARDS,MODEL,EVAL,SUMMARY,digest,source
from path_geometry import TASKS,VARIANTS,XY,TILT

COLLECTOR='2bc565e9f5c9c6be4ff9791e93deeccbcf42e1b24b7f35dbc534eeb9d3e81116'
FLAGS=['abnormal','assembly_contact_force','oob','success','time_out']


def metrics(frames):
    assert frames.ndim==2 and frames.shape[1]==len(COLS) and frames.dtype==np.float32
    assert np.isfinite(frames).all()
    x,y,z,u,roll,pitch,yaw,force=frames[:,:8].T
    assert np.allclose(np.abs(roll)+np.abs(pitch),u,atol=1e-6,rtol=1e-6)
    assert (force>=0).all()
    d=np.sqrt(x*x+y*y)
    return np.stack((d,z,u),1)


def safety(frames,pose):
    f=frames[:,7]>50.
    p=frames[:,12:15]
    o=((p<np.array([0.,-.675,-.05],np.float32))|(p>np.array([1.,.675,1.],np.float32))).any(1)
    win=(pose[:,0]<XY)&(pose[:,1]<.001)&(pose[:,2]<TILT)
    return np.stack((f,o,win),1)


def validate(tape,row):
    assert tape['seed']==row['seed'] and tape['model']==MODEL and tape['row']==row
    assert tape['cols']==list(COLS) and tape['collector']==COLLECTOR and tape['source']==EVAL
    assert row['flags']==FLAGS and row['factor']==.9 and row['excluded']==0
    assert row['lane']==list(range(2560)) and row['sha']==MODEL
    assert tuple(row['names'][j] for j in VARIANTS)==TASKS
    assert row['task']==np.repeat(VARIANTS,512).tolist()
    steps=np.array(row['length'])
    assert (steps>0).all() and (steps<=375).all()
    end=steps.cumsum()-1
    y=np.array(row['outcome'],bool)
    assert y.shape==(2560,5) and not y[:,0].any() and y.any(1).all()
    assert np.array_equal(steps==375,y[:,4])
    assert not (y[:,1]&y[:,2]).any()
    frames=tape['frames'].numpy()
    assert frames.shape==(steps.sum(),len(COLS))
    p=metrics(frames)
    cues=safety(frames,p)
    # A norm at the last bit of the XY boundary can round differently on the CPU.
    # Do not silently accept any difference.
    np.testing.assert_array_equal(cues[end],y[:,1:4])
    cues[end]=False
    assert not cues.any()
    return p,frames


def inspect(root,seed,card,retain=False):
    folder,model,want,record,bank=source(root,seed,card)
    new=root/'pose104'/str(seed)
    p=new/'pose104a.json'
    data=json.loads(p.read_bytes())
    old=json.loads((folder/(KEY+'.json')).read_bytes())
    assert data['bank']==old['bank']==bank and data['info']==old['info']
    assert data['horizon_steps']==old['horizon_steps']==375
    assert data['quick_per_task']==old['quick_per_task']==4096
    assert len(data['trials'])==len(old['trials'])==8
    log=Path('five-pose104a-'+str(seed)+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED five-pose104a-{seed} {card}')==1
    emits=[r.split()[1:] for r in lines if r.startswith('POSE_BATCH ')]
    assert len(emits)==8 and len([v for v in lines if v.startswith('EVAL_DONE 2560 ')])==8
    index=[]
    batches=[]
    for i,(r,b) in enumerate(zip(data['trials'],old['trials'],strict=True)):
        assert r['seed']==b['seed']==seed+i
        assert all(r[k]==b[k] for k in ('seed','model','sha','factor','initial','names','flags',
                  'excluded','lane','task','slots','tag','start_xy_z_tilt'))
        proof=new/f'{seed+i}.pt'
        h=digest(proof)
        assert emits[i]==[str(seed+i),str(sum(r['length'])),h]
        tape=torch.load(proof,weights_only=True,map_location='cpu')
        pose,frames=validate(tape,r)
        length=np.array(r['length'])
        same_time=length==b['length']
        y=np.array(r['outcome'])
        same_flags=(y==b['outcome']).all(1)
        matched=same_time&same_flags
        flags=np.array(b['outcome'],bool)
        failed=flags[:,:3].any(1)|~flags[:,3]
        index.append(dict(hash=h,batch=i,steps=len(pose),trials=len(length),
                          different_length=int((~same_time).sum()),different_outcome=int((~same_flags).sum()),
                          different=int((~matched).sum()),different_fail=int((failed&~matched).sum()),
                          failed=int(failed.sum()),same_action_counts=r['raw_over_09_10']==b['raw_over_09_10']))
        if retain:
            batches.append((r,pose,frames,matched))
    info=dict(seed=seed,gpu=card,model=want,bank=bank,original=record,record=digest(p),
              log=digest(log),identical=data==old,batches=index)
    return info,batches


def run(root):
    assert digest(Path(__file__).with_name('pose_replay.py'))==COLLECTOR
    results=[inspect(root,s,g)[0] for s,g in zip(SEEDS,BOARDS,strict=True)]
    totals={k:sum(v[k] for rec in results for v in rec['batches']) for k in
            ('steps','trials','different_length','different_outcome','different','different_fail','failed')}
    assert totals['trials']==102400 and totals['failed']==448
    return dict(ref=SUMMARY,observer=COLLECTOR,model=MODEL,totals=totals,records=results)


if __name__=='__main__':
    if len(sys.argv)==3:
        j=int(sys.argv[2])
        print(json.dumps(inspect(Path(sys.argv[1]),SEEDS[j],BOARDS[j])[0],allow_nan=False))
    else:
        print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

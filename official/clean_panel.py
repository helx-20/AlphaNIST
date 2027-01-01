"""Read the five complete held-out banks. Require the exact approved mask and every lane."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
from initial_screen import BANKS,SEEDS,KEYS
from stable_engine import digest

CERT='63ced9898430846558861e9382797f93da7394ffd276be57e7ee205bf3b2c7d1'
TASKS=('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')
COLLECTORS={'543532ea442093ad0de415323e3e51c4c24cb06652edead222b871dd063bf705':(1.,),'ce0f2b94f7005be49ecf33c305d79f3fd396fd1e222c987ead108140da964296':(.6,.4),'4d466b3811ca4e82ec5899449bc8a40f49a06de15a2ffafff079c678cc7cc684':(.6,.5,.4)}
COLUMNS=('trials','success','force','joint','out','timeout','any_safety','failure')


def stats(flags):
    assert flags.ndim==2 and flags.shape[1]==5
    a,f,o,s,t=flags.T
    safe=a|f|o
    win=s&~safe
    late=t&~(safe|s)
    assert (win|safe|late).all()
    return [len(flags),*map(lambda x:int(x.sum()),(win,f,a,o,late,safe,~win))]


def parse(path,cert,k,actor,scale):
    d=json.loads(path.read_bytes())
    seed=SEEDS[k]
    assert d['bank']==BANKS[k] and d['screen']==CERT and d['engine']==cert['engine']
    assert d['collector'] in COLLECTORS and d['noise']==scale and scale in COLLECTORS[d['collector']]
    if scale!=1.:
        old=np.asarray(d['original_std'],dtype=np.float32)
        new=np.asarray(d['applied_std'],dtype=np.float32)
        assert old.shape==(8,) and np.isfinite(old).all() and (old>0).all()
        assert np.array_equal(new,old*np.float32(scale))
    assert tuple(d['info']['tasks'])==TASKS and d['replaced']==cert['rows'][k]['replaced']
    assert d['horizon_steps']==375 and d['quick_per_task']==4096 and len(d['trials'])==8
    slots=np.array([r['slots'] for r in d['trials']],dtype='<i8')
    assert slots.shape==(8,2560) and slots.min()>=0 and slots.max()<8192
    assert hashlib.sha256(slots.tobytes()).hexdigest()==cert['rows'][k]['paired']
    flags=[]
    inputs=[]
    for i,r in enumerate(d['trials']):
        assert r['seed']==seed+i and r['sha']==actor and r['factor']==.9 and r['excluded']==0
        assert tuple(r['flags'])==KEYS[1:] and r['lane']==list(range(2560))
        assert [r['names'][j] for j in r['task']]==[name for name in TASKS for _ in range(512)]
        assert len(r['length'])==2560 and min(r['length'])>=1 and max(r['length'])<=375
        f=np.asarray(r['outcome'])
        assert f.shape==(2560,5) and np.isin(f,[0,1]).all() and f.any(1).all()
        flags.append(f.astype(bool))
        inputs.append(r['initial'])
    y=np.stack(flags).reshape(8,5,512,5)
    z=stats(y.reshape(-1,5))
    t=[stats(y[:,j].reshape(-1,5)) for j in range(5)]
    assert np.array_equal(np.sum(t,axis=0),z)
    record=dict(seed=seed,sha=digest(path),device=d['card'],node=d['host'],collector=d['collector'],
                inputs=inputs,counts=z,tasks=t,slots=int(np.unique(slots).size),redrawn=sum(d['replaced']))
    return record,slots,y.reshape(-1,5)


def panel(folder,screen,actor,scale,partial=False):
    assert digest(screen)==CERT
    cert=json.loads(screen.read_bytes())
    rows=[]
    for k,seed in enumerate(SEEDS[1:],1):
        p=folder/f'{seed}.json'
        if partial and not p.exists():continue
        rows.append(parse(p,cert,k,actor,scale)[0])
    assert rows
    total=np.sum([r['counts'] for r in rows],axis=0).tolist()
    tasks=np.sum([r['tasks'] for r in rows],axis=0).tolist()
    assert total[0]==len(rows)*20480 and total[1]+total[-1]==total[0]
    if not partial:
        assert len(rows)==5 and total[0]==102400 and sum(r['redrawn'] for r in rows)==9
    return dict(scale=scale,actor=actor,screen=CERT,rows=rows,columns=list(COLUMNS),order=TASKS,
                counts=total,tasks=tasks,distinct=sum(r['slots'] for r in rows),
                fraction=total[1]/total[0],threshold=(1000*total[-1]<=total[0]) if len(rows)==5 else None)


if __name__=='__main__':
    d=panel(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],float(sys.argv[4]),len(sys.argv)==6 and sys.argv[5]=='partial')
    print(json.dumps(d,allow_nan=False,indent=2))

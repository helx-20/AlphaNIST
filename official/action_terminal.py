"""Compare RJ45 termination causes at the end of a training window and on fixed initial slots."""
from pathlib import Path
import sys,ast,json,re
import numpy as np
import torch
from state_risk import digest
from five_banks import BANKS
from reach_parent import BANK
from slot_probe import read
import focus_panel

TERMS=('time_out','assembly_contact_force','oob','progress_context','abnormal','success','solver_fault')
FLAGS=('abnormal','assembly_contact_force','oob','success','time_out')
TAGS=('start_random','start_assembled','start_near_assembled','start_pick','grasped_near_goal',
      'start_grasped','start_near_grasped')
EVAL='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'
GUARD='523566090bb2a6c50d38f367e45e9911a798cd98e56e71387c1d48e3f3348e41'
HERE=Path(__file__).resolve().parent


def enabled(lines,count):
    groups=[s.split('|') for s in lines if re.match(r'^\|\s*[0-6]\s*\|\s*(?:'+'|'.join(TERMS)+r')\s*\|\s*(True|False)\s*\|$',s)]
    rows=[(int(x[1]),x[2].strip(),x[3].strip()=='True') for x in groups]
    assert sorted(rows)==sorted([(i,k,i==0) for i,k in enumerate(TERMS)]*count),rows[:8]


def training(folder,d,tick):
    log=folder/'prefix.log'
    env=folder/'params/env.yaml'
    assert digest(log)==d['log'] and digest(folder/'record.json')==d['release']
    assert digest(folder/f"model_{d['age']}.pt")==d['sha']
    lines=log.read_text().splitlines()
    enabled(lines,2)
    assert lines.count('CAP 0.0')==2 and not any(s.startswith('SOLVER_FAULT') for s in lines)
    config=env.read_text().splitlines()
    assert all(t in config for t in ['episode_length_s: 14.0','decimation: 4','  dt: 0.01'])
    assert all('  '+k+':' in config for k in TERMS)
    def load(k):
        row,=[ast.literal_eval(s.split(' ',2)[2]) for s in lines if s.startswith(f'{k} {tick} ')]
        row=np.asarray(row)
        assert (row>=0).all() and np.array_equal(row,row.astype(int))
        return row.astype(int)
    five=load('FIVE_WINDOW')
    rj=load('RJ_WINDOW')
    assert five.shape==(5,5) and rj.shape==(7,5) and five[:,0].sum()==32*100*8192
    np.testing.assert_array_equal(rj.sum(0),five[-1])
    steps,done,clean,safety,any_success=rj.T
    assert (done>0).all() and (clean<=any_success).all() and (any_success-clean<=safety).all()
    count=np.column_stack((done,clean,safety,done-clean-safety,steps))
    assert (count>=0).all()
    return count,digest(env)


def count(tags,flags,length,limit):
    assert limit in (350,375) and np.isin(tags,np.arange(7)).all()
    assert flags.shape==(len(tags),5) and flags.dtype==np.bool_
    assert length.shape==tags.shape and (length>=1).all() and (length<=375).all()
    assert flags.any(1).all() and np.array_equal(flags[:,4],length==375)
    safety=flags[:,:3].any(1)&(length<=limit)
    clean=flags[:,3]&~safety&(length<=limit)
    timeout=~(safety|clean)
    assert (length[timeout]>=limit).all()
    one=np.ones(len(tags),int)
    def tab(v):
        return np.bincount(tags,weights=v,minlength=7).astype(int)
    return np.column_stack([tab(v) for v in (one,clean,safety,timeout,np.minimum(length,limit))])


def evaluation(root,name,d,banks):
    rows=[]
    for entry,(seed,sha) in zip(d['records'],BANKS.items(),strict=True):
        folder=root/'fiveBanks'/str(seed)
        log=Path(f'five-{name}-{seed}.log')
        path=folder/(name+'.json')
        h=entry['models'][name]
        assert entry['seed']==seed and entry['bank']==sha
        assert digest(log)==entry['logs'][name]['log'] and digest(path)==h['record']
        lines=log.read_text().splitlines()
        enabled(lines,1)
        assert len([s for s in lines if s.startswith('FIVE_DEV ') and s.endswith(EVAL)])==1
        raw=json.loads(path.read_bytes())
        assert raw['bank']==sha and tuple(raw['info']['tags'])==TAGS and raw['horizon_steps']==375
        assert raw['quick_per_task']==4096 and len(raw['trials'])==8
        for i,t in enumerate(raw['trials']):
            assert t['seed']==seed+i and tuple(t['flags'])==FLAGS and t['factor']==.9 and t['sha']==h['sha']
            assert t['excluded']==0 and t['lane']==list(range(2560))
            ids=np.array(t['slots'])
            assert ids.shape==(2560,) and ids.min()>=0 and ids.max()<8192
            cells=banks[seed][ids]
            assert np.array_equal(cells%5,np.repeat(np.arange(5),512))
            assert np.array_equal(cells//5,t['tag'])
            assert t['task']==[t['names'].index(k) for k in raw['info']['tasks'] for _ in range(512)]
            assert raw['info']['tasks'][-1]=='rj45'
            flags=np.asarray(t['outcome'])
            assert np.isin(flags,[0,1]).all() and flags.shape==(2560,5)
            rows.append((cells[-512:]//5,flags[-512:].astype(bool),np.asarray(t['length'])[-512:]))
    a,b,c=[np.concatenate(z) for z in zip(*rows,strict=True)]
    assert len(a)==20480
    short,long=[count(a,b,c,k) for k in (350,375)]
    u=d['totals'][name]
    assert long.sum(0)[:4].tolist()==[20480,*(u[k][-1] for k in ('by_task','safety','timeout'))]
    assert short[:,1].sum()==sum(row['models'][name]['completed_by']['350'][-1] for row in d['records'])
    assert (short[:,2]<=long[:,2]).all()
    return short,long,b.sum(0).tolist(),int((b[:,:3].sum(1)>1).sum())


def summarize(x,y,z):
    for a in (x,y,z):
        assert a.shape==(7,5) and (a[:,0]>0).all() and (a>=0).all()
        assert np.array_equal(a[:,0],a[:,1:4].sum(1))
    assert np.array_equal(y[:,0],z[:,0])
    def apply(dist,data):
        w=dist[:,0]/dist[:,0].sum()
        # Average one rate per category under the specified empirical composition.
        return (w@(data[:,1:]/data[:,0,None])).tolist()
    return dict(training=apply(x,x),at_test_mix=apply(z,x),short=apply(y,y),test=apply(z,z),
                short_at_train_mix=apply(x,y),min_train_safety=float((x[:,2]/x[:,0]).min()),
                max_short_safety=float((y[:,2]/y[:,0]).max()))


def run(root,age,group):
    assert group in (89,93) and age in range(73,81)
    if group==89:
        native=focus_panel
    else:
        import aim_panel as native
    files={}
    d=read(native.reference(age),files)
    assert d==native.evidence(age) and d['tasks'][-1]=='rj45'
    assert digest(HERE/'evaluate.py')==EVAL and digest(HERE/'guard.py')==GUARD
    q=root/'target20/pool62/shared.pt'
    assert digest(q)==BANK
    old=torch.load(q,map_location='cpu',weights_only=True)
    assert tuple(old['info']['tags'])==TAGS and old['info']['tasks']==d['tasks']
    assert old['report']['overlap']==0 and old['report']['size']==262144
    n=torch.bincount(old['cells']).reshape(7,5)[:,-1]
    banks={}
    for k,h in BANKS.items():
        p=root/'fiveBanks'/str(k)/'bank.pt'
        assert digest(p)==h
        t=torch.load(p,map_location='cpu',weights_only=True)
        assert all(old['info'][key]==t['info'][key] for key in ('tags','tasks'))
        banks[k]=t['cells'].numpy()
    results={}
    for m in native.NEW:
        key=native.label(m,age)
        kk=76 if age<=76 else 80
        directory=root/'transport50/review'/f'renew{kk}{m}'/str(age*1000)/'growtree_five_4096_0'
        x,env=training(directory,d['training'][key],(age-kk+4)*32000)
        y,z,flags,several=evaluation(root,key,d,banks)
        results[m]=dict(label=key,env=env,training=x.tolist(),short=y.tolist(),test=z.tolist(),
                        flags=flags,multiple=several,rates=summarize(x,y,z))
    return dict(group=group,age=age,files=files,code=digest(Path(__file__)),eval_code=EVAL,
                guard=GUARD,bank=BANK,slots=n.tolist(),tags=TAGS,terms=TERMS,bits=FLAGS,
                columns=['completed','clean','safety','timeout','steps'],results=results)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==4
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])),indent=1,allow_nan=False))

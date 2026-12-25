"""Paired native change, scaled change and the change in scaling gain, all versus 84k."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from fixed_five import TASKS,STAMP,verify
from five_development import audit,five_log,summary
from rank_sensitivity import draw_by_task
from long_panel import indicators
from global_suite import lanes
from replica_metric import check_slots
from renew_report import pair
from state_risk import load,digest
from noise_grid_report import receipt,PROGRAM,PROOF
import noise_grid as grid
from stride_scale import AGES,SEEDS,MULT,BANKS,CARDS,HERE,STD,EVAL,stride_source,key,make,filename,path

PIN='f792779c398016be0b2d51a17cf3be8d684c2e1cd009c84e475831e6be970f54'
ORIGINAL='506aa07210556667a2a285683e532949960f54a93b1a36db8fa877f583c6227a'
TYPES=('native','scaled','interaction')
ORDER=tuple(key(a,m) for a in AGES for m in (False,True))


def limits(v):
    assert v.shape[-1]==8
    r=v.reshape(*v.shape[:-1],4,2)
    z=r[...,1:,:]-r[...,:1,:]
    out=np.concatenate([z,z[...,1:2]-z[...,:1]],axis=-1)
    np.testing.assert_allclose(out[...,2],(r[...,1:,1]-r[...,1:,0])-
                               (r[...,:1,1]-r[...,:1,0]),atol=1.e-11,rtol=1.e-10)
    return out


def infer(y,slots,reps=5000):
    assert tuple(y)==ORDER
    a=np.stack([y[n] for n in ORDER],-1)
    assert a.dtype==np.bool_ and a.shape==(*slots.shape,8)
    values=limits(a.mean((0,1,2))*100.)
    sims=limits(draw_by_task(a,slots,reps).mean(0))
    assert values.shape==(3,3) and sims.shape==(reps,3,3)
    se=sims.std(0,ddof=1)
    ok=se>1.e-11
    q=None
    if ok.any():
        q=float(np.quantile(np.max(np.abs((sims[:,ok]-values[ok])/se[ok]),axis=1),.95))
    rows={}
    for i,a in enumerate(AGES[1:]):
        r=rows[str(a)]={}
        for j,m in enumerate(TYPES):
            h=float(q*se[i,j]) if ok[i,j] else None
            v=float(values[i,j])
            r[m]=dict(pp=v,se=float(se[i,j]),
                      joint=[v-h,v+h] if h is not None else None,
                      single=np.quantile(sims[:,i,j],[.025,.975]).tolist() if ok[i,j] else None)
    return dict(family=9,seed=7341,draws=reps,critical=q,rows=rows)


def parents(root):
    assert digest(HERE/'stride_scale.py')==PIN and digest(HERE/'evaluate.py')==EVAL
    assert digest(grid.FILE)==PROOF and digest(HERE/'noise_grid.py')==PROGRAM
    sweep=Path('noiseGrid78full.json')
    assert digest(sweep)==ORIGINAL
    old=json.loads(sweep.read_bytes())
    metadata=json.loads(grid.FILE.read_bytes())
    verify(old)
    files={sweep.name:ORIGINAL,grid.FILE.name:PROOF}
    jobs={}
    previous={}
    scales={}
    for a in AGES:
        native=key(a,False)
        scaled=key(a)
        p,origin=stride_source.source(root,native)
        f=Path(f'stride{a+1}ppo{a}.json')
        ref=json.loads(f.read_bytes())
        assert verify(ref)==verify(old)
        assert ref['training'][native]==origin
        assert origin['entropy_on']==3000 and origin['entropy_off']==0
        assert p.name==f'model_{a}000.pt' and digest(p)==origin['sha']
        files[f.name]=digest(f)
        previous[native]=ref
        jobs[native]=(p,origin['sha'],origin['log'])
        state=load(p)['actor_state_dict']
        if a==84:
            assert metadata['native']['o']==origin['sha']==grid.PINS['o']
            q=grid.checkpoint(root,scaled)
            meta=metadata['models'][scaled]
            assert meta['multiplier']==MULT and meta['gpu']==list(CARDS)
            grid.validate(load(q),grid.build(scaled,state))
            assert digest(q)==meta['sha']
            jobs[scaled]=(q,meta['sha'],PROOF)
            previous[scaled]=old
        else:
            doc=filename(a)
            cfg=json.loads(doc.read_bytes())
            assert cfg==make(root,a,False,(p,origin)) and cfg['program']==PIN
            assert cfg['inputs']==metadata['inputs'] and cfg['n']==metadata['n']==9600
            files[doc.name]=digest(doc)
            q=path(root,a)
            jobs[scaled]=(q,cfg['sha'],files[doc.name])
        s=state[STD]
        t=load(q)['actor_state_dict'][STD]
        assert torch.equal(t,s*MULT) and (s>0).all() and torch.isfinite(s).all()
        scales[str(a)]=dict(native=s.tolist(),scaled=t.tolist())
    assert tuple(jobs)==ORDER and len({r[1] for r in jobs.values()})==8
    return old,files,jobs,previous,scales


def run(root):
    old,files,jobs,previous,scales=parents(root)
    models={n:(n,t[0]) for n,t in jobs.items()}
    values={n:[] for n in jobs}
    records=[]
    slots=[]
    for j,(seed,stamp) in enumerate(BANKS.items()):
        assert SEEDS[j]==seed
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        d,raw,slot=audit(folder,seed,models)
        logs={}
        for k,(p,h,source) in jobs.items():
            r=d['models'][k]
            assert r['sha']==h
            logs[k]=five_log('original',k,seed,r,p,source,folder)
            assert logs[k]['gpu']==CARDS[j]
            if k in previous:
                b=previous[k]['records'][j]
                assert logs[k]==b['logs'][k] and r==b['models'][k]
            if k==key(84):
                receipt(k,3,seed)
            if k.startswith('d71o'):
                lines=Path(f'five-{k}-{seed}.log').read_text().splitlines()
                assert [v for v in lines if v.startswith(('STRIDE_SCALE ','MEAN_ACTIONS '))]==[
                    f'STRIDE_SCALE {k} evaluate.py {PIN} {k[-2:]} {MULT}']
            values[k].append(lanes(folder/(k+'.json'),r,raw[k]))
        slots.append(slot)
        records.append(dict(**d,logs=logs))
    slots=np.stack(slots)
    check_slots(slots)
    z=dict(machine='original',order=list(jobs),records=records,manifest=STAMP,slots=37530,trials=102400,
           totals=summary(records,list(jobs)),tasks=list(TASKS),cards=list(CARDS),files=files,scales=scales)
    assert verify(z)==verify(old)
    for k,r in previous.items():
        assert z['totals'][k]==r['totals'][k]
    data={k:indicators(*np.stack(v,axis=1)) for k,v in values.items()}
    for k,r in z['totals'].items():
        for col,name in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert data[k][col].sum((0,2)).tolist()==r[name]
    s=z['stats']=infer({k:v['clean'] for k,v in data.items()},slots)
    paired=z['paired']={}
    for a in AGES:
        r=paired[str(a)]=dict(gain=pair(data[key(a)],data[key(a,False)]))
        if a==84:
            continue
        for i in (0,1):
            r[TYPES[i]]=pair(data[key(a,bool(i))],data[key(84,bool(i))])
        p=s['rows'][str(a)]
        for i in (0,1):
            assert abs(p[TYPES[i]]['pp']-r[TYPES[i]]['clean']['net']/1024)<1.e-9
        v=r['gain']['clean']['net']-paired['84']['gain']['clean']['net']
        assert abs(p['interaction']['pp']-v/1024)<1.e-9
    assert [paired[str(a)]['native']['clean']['net'] for a in (88,92)]==[4,-33]
    return z


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))

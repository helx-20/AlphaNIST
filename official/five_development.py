"""Compare final clean successes on five previously opened banks. No admission decisions."""
from ast import literal_eval
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from five import TASKS
from five_banks import BANKS, BASE, EVAL, source, destination, locate
from light_report import checkpoint
from search_scoring import audit,contrasts
from search_training import pair
from state_risk import digest

BANK_MANIFEST='ccf820e9f61ee0e5c85583419b44aa92da5c54739a576b0141b22a5306c252d4'
ORIGINAL_RECORD='a1f54b3c8e8f2c6f301cceaa77c886e8902392b7f03df8a6d6bdc59221497d8e'
CONTROL_RECORD={'original':'0813dfd933f5c007d0ff8d2d388182369330eda78ac5b0c94e1d481227ba0297',
                'eight':'6c511e260f6256804aa1a9715077eed304312e3d72a19ae01adbedb5959fa0f6'}
ORDERS={
    9:["bandweak","band","bandfirm","bandtotal"],
    10:["jointcost","jointsoft","jointfail","bytask"],
    11:["exceptplug","lowplug","onlyplug","eighth"],
    12:["hazards","delays","afterfive","latehazard"],
    13:["softtime","producttime"],
    14:["retainbroad","retainmean"],
    15:["protect","protectret"],
    16:["strata","stratarisk"],
    17:["weaklong","celllong"],
    18:["bandlong","bandvar"],
    19:["bandfloor","bandlimit"],
    20:["bandfront","bandback"],
    21:["bandlight","bandheavy"],
    22:["nested","halftask"],
    23:["tasklight","taskheavy"],
    24:["bandstrata","taskstrata"],
    25:["latelight","lateheavy"],
    26:["afterone","aftersixteen"],
    27:["laterecent","latelong"],
    28:["latetask","lateband"],
}


def official():
    path,sha,log=locate('original','official')
    c=checkpoint(path,1000,.006)
    assert c['sha']==sha
    lines=Path('balancedStableA.log').read_text().splitlines()
    def rows(key):
        return [s for s in lines if s.startswith(key+' ')]
    start=Path(Path('stable.path').read_text().strip())
    assert digest(start)==BASE
    assert sorted(rows('SAMPLER'))==[f'SAMPLER {i} BalancedVariantScore 5 7' for i in (66,67)]
    assert sorted([v.split()[1:3] for v in rows('RISK_START')])==[['control','66'],['control','67']]
    assert len(rows('CONTINUE'))==2 and all(s.split()[1:4]==[str(start),'next','53001'] for s in rows('CONTINUE'))
    assert len(rows('FIVE_OFFICIAL'))==2 and set(rows('CAP'))=={'CAP 0.0'}
    for k in ('SOLVER_FAULT','PPO_REDUCTION','TARGET_START','LIGHT_START','SPLIT_TOTAL','SEARCH_START'):
        assert not rows(k)
    _,ticks,counts=rows('TRAIN_END')[0].split(' ',2)
    assert len(rows('TRAIN_END'))==1 and int(ticks)==32000 and literal_eval(counts)[0]==0
    windows=rows('FIVE_WINDOW')
    assert [int(v.split()[1]) for v in windows]==list(range(3200,32001,3200))
    x=np.array([literal_eval(v.split(' ',2)[2]) for v in windows])
    assert x.shape==(10,5,5) and (x==x.astype(int)).all()
    assert (x[:,:,0].sum(1)==8192*3200).all()
    agg=x.sum((0,1)).astype(int).tolist()
    assert agg[1]==literal_eval(counts)[1]
    assert agg[0]==262144000 and agg[1]==3642784
    return dict(start=BASE,model=c,log=log,arm='adaptive',entropy=.006,seeds=[66,67],
                solver_faults=0,task_counts=x.sum(0).astype(int).tolist(),
                total=dict(steps=agg[0],done=agg[1],failed=agg[1]-agg[2],safety=agg[3]))


def five_log(machine,name,seed,entry,model,train_log,folder):
    tag=f'five-{name}-{seed}'
    log=Path(tag+'.log')
    lines=log.read_text().splitlines()
    def records(key):
        return [s for s in lines if s.startswith(key+' ')]
    header,=records('FIVE_DEV')
    gpu=int(header.split()[4])
    assert gpu in range(4 if machine=='original' else 8)
    if machine=='original':
        card='RTX 3090' if gpu in (2,3) else 'RTX 4090'
        assert f'NVIDIA GeForce {card},' in records('EVAL_START')[0]
    assert header==f'FIVE_DEV {machine} {name} {seed} {gpu} {entry["sha"]} {train_log} {BANKS[seed]} {EVAL}'
    begin,=records('EVAL_START')
    assert begin.split()[1]==str(gpu) and Path(begin.split()[-1])==model
    assert len(records('EVAL_DONE'))==8 and all(v.startswith('EVAL_DONE 2560 ') for v in records('EVAL_DONE'))
    summary=digest(folder/(name+'-summary.json'))
    assert records('EVAL_FILES')==[f'EVAL_FILES {tag} {entry["record"]} {summary}']
    assert records('EVAL_VERIFIED')==[f'EVAL_VERIFIED {tag} {gpu}']
    return dict(log=digest(log),gpu=gpu,summary=summary)


def combine(banks,slots,order,reference,others):
    assert len(banks)==len(slots)==5 and reference in order and len(set(order))==len(order)
    assert all(set(v)==set(order) for v in banks)
    raw={m:np.stack([v[m] for v in banks]) for m in order}
    keys=list(others)
    assert len(keys)==len(set(keys)) and set(keys)<=set(order)-{reference}
    z=np.stack([raw[k].astype(np.int8)-raw[reference].astype(np.int8) for k in keys],axis=-1)
    assert z.shape==(5,5,4096,len(keys))
    changes=contrasts(z,np.stack(slots),keys)
    for j,m in enumerate(keys):
        d=z[...,j]
        gain,loss=int((d>0).sum()),int((d<0).sum())
        assert gain-loss==int(d.sum()) and abs(changes[m]['macro']['pp']-100*(gain-loss)/d.size)<1.e-10
        changes[m].update(wins=gain,losses=loss,net=gain-loss,by_bank=d.sum((1,2)).tolist(),
                          by_task=d.sum((0,2)).tolist())
    return changes


def summary(entries,order):
    result={}
    for m in order:
        rows=[v['models'][m] for v in entries]
        assert len(rows)==5 and len({r['sha'] for r in rows})==1
        n=sum(r['success'] for r in rows)
        counts={k:np.sum([q[k] for q in rows],axis=0).tolist() for k in ('by_task','safety','timeout')}
        assert n==sum(counts['by_task']) and np.all(np.sum(list(counts.values()),axis=0)==20480)
        result[m]=dict(success=n,macro=n/102400,sha=rows[0]['sha'],**counts)
    return result


# Additional evaluations of earlier models, outside the current selection.
# Each archive key identifies one checkpoint and its original 8741 record.
ARCHIVE={901:('long',54),902:('history',51),903:('broad',53),
         904:('mean',51),905:('score',51),
         906:('pulse',53),907:('sparse',53),908:('narrow',53)}


def plan(wave):
    if wave in ARCHIVE:
        return 'eight',['ordinary',ARCHIVE[wave][0]]
    if wave==55:
        return 'original',['ordinary','official']
    if wave in (55000,57000,59000):
        return 'original',[m+str(wave//1000) for m in ('plain','fixed','fresh')]
    return ('original' if wave==11 else 'eight'),['ordinary',*ORDERS[wave]]


def existing(root,m,wave):
    stem,it=source(m)
    if m=='ordinary':
        return root/'revisit53',stem
    if wave in (55,11) or it>54000 and not m.startswith('fresh'):
        return root/'validation8741',stem+'-'+str(it)
    if wave in ARCHIVE:
        assert m==ARCHIVE[wave][0]
        return root/f'study{ARCHIVE[wave][1]}',stem
    if wave in (9,10,12):
        return root/('study'+str(48+wave)),stem
    return root/'fiveBanks'/'8741',m


def run(root,wave):
    machine,order=plan(wave)
    trained={m:locate(machine,m) for m in order}
    sources={m:dict(sha=v[1],log=v[2]) for m,v in trained.items()}
    if order[0]=='ordinary':
        control=json.loads(Path(source('ordinary')[0]+'.json').read_bytes())
        for m in order[1:]:
            if m=='official':
                sources[m]['adaptive']=official()
                continue
            p=Path(source(m)[0]+'.json')
            r=json.loads(p.read_bytes())
            pair(control,r)
            sources[m]['training']=digest(p)
    assert len(set(t[1] for t in trained.values()))==len(order)
    entries=[]
    ys=[]
    slots=[]
    for seed in BANKS:
        frames={}
        for m in order:
            folder,key=existing(root,m,wave) if seed==8741 else (destination(root,seed,m)[0],m)
            frames.setdefault(folder,{})[m]=(key,trained[m][0])
        merged={}
        records={}
        logs={}
        base=None
        for folder,models in frames.items():
            r,y,sl=audit(folder,seed,models)
            sub=r.pop('models')
            if base is None:
                base=r
                slots.append(sl)
            assert r==base and np.array_equal(sl,slots[-1])
            assert r['bank']==BANKS[seed] and r['seed']==seed
            for m,v in sub.items():
                if folder.parent==root/'fiveBanks':
                    logs[m]=five_log(machine,m,seed,v,trained[m][0],trained[m][2],folder)
                elif m in ('ordinary','official'):
                    expected=CONTROL_RECORD[machine] if m=='ordinary' else ORIGINAL_RECORD
                    assert v['record']==expected
            merged.update(y)
            records.update(sub)
        ys.append(merged)
        entries.append(dict(**base,models=records,logs=logs))
    bank_rows=[{k:r[k] for k in ('seed','bank','initial','slots')} for r in entries]
    stamp=hashlib.sha256(json.dumps(bank_rows,sort_keys=True).encode()).hexdigest()
    assert stamp==BANK_MANIFEST and sum(sum(r['slots']) for r in entries)==37530
    result=summary(entries,order)
    reference=order[0]
    comparison=combine(ys,slots,order,reference,order[1:])
    out=dict(machine=machine,wave=wave,order=order,reference=reference,training=sources,
             tasks=list(TASKS),manifest=stamp,slots=37530,trials=102400,
             totals=result,contrasts=comparison,records=entries)
    if wave>1000:
        out['vs_fixed']=combine(ys,slots,order,order[1],order[2:])
    return out


if __name__=='__main__':
    assert len(sys.argv)==3
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

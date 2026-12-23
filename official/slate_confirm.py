"""Select once per slate, then train and test against two new ordinary controls."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from five import TASKS
from parallel_report import check_stage,provenance,path_check,exact,LAB,JOBS,EVALUATOR
from search_confirm import references as initial_refs,distinct,trained
from search_trial import Trial,START,SAFETY,ONLINE
from risk_bands import BANDS
from search_scoring import SCREEN,audit,confirmation
from variant_study import BASELINE
from state_risk import digest,load


def protocol(wave):
    if wave==4:
        import variant_study as spec
    elif wave==5:
        import tune_study as spec
    elif wave==6:
        import memory_study as spec
    elif wave==7:
        import blend_study as spec
    elif wave==8:
        import prior_study as spec
    elif wave==9:
        import band_study as spec
    elif wave==10:
        import mix_study as spec
    elif wave==11:
        import cap_study as spec
    elif wave==12:
        import tilt_study as spec
    elif 13<=wave<30:
        import paired_groups as spec
        if wave not in spec.GROUPS:
            raise ValueError(wave)
    else:
        raise ValueError(wave)
    return spec


def seed_pair(w):
    assert 2<=w<=32
    return [66+4*w,68+4*w]


def tables(w):
    assert 2<=w<=32
    return [2450000+1000*w+100*j for j in range(4)]


def reference_sha(wave):
    if 13<=wave<30:
        return protocol(wave).BASELINE
    return protocol(8).BASELINE if wave in (8,11) else BASELINE


def reference(wave):
    if 13<=wave<30:
        return protocol(wave).reference()
    ref=Path('historyScreen.json' if wave in (8,11) else 'parallelStudy.json')
    assert digest(ref)==reference_sha(wave)
    raw=json.loads(ref.read_text())
    return protocol(8).baseline(raw) if wave in (8,11) else raw


def choose(source,base,wave):
    spec=protocol(wave)
    if 13<=wave<30:
        return spec.candidate(source,base,wave)
    assert spec.SEEDS==seed_pair(wave) and spec.BANKS==tables(wave)
    assert source['baseline']==reference_sha(wave) and source['selection_only'] is True
    assert source['tasks']==list(TASKS) and source['start']==base['start']==START
    assert source['order']==list(spec.SLATE)
    assert source['evaluation']['bank']==base['evaluation']['bank']==SCREEN
    assert source['evaluation']['seed']==8741
    targets=source['evaluation']['models']
    assert set(targets)=={'start','ordinary',*spec.SLATE}
    for name in ('start','ordinary'):
        assert targets[name]==base['evaluation']['models'][name]
    ref=source['training']['ordinary']
    assert ref==base['training']['ordinary']
    assert set(source['reports'])==set(source['training'])=={'ordinary',*spec.SLATE}
    for name,r in source['training'].items():
        assert r['stem']==Trial(name,66,1000).stem
        assert r['ranks']==ref['ranks'] and r['initial_lr']==ref['initial_lr']
        assert r['updates']==1000 and r['total']['steps']==262144000
        assert r['solver_faults']==r['entropy']==0
        a=targets[name]
        assert r['model']['sha']==a['sha']
        assert len(a['by_task'])==5 and sum(a['by_task'])==a['success']
        assert all(type(x) is int and 0<=x<=4096 for x in a['by_task'])
    net,m=spec.nominate({k:targets[k]['success'] for k in source['training']})
    assert net==source['net'] and m==source['nomination']
    for k,n in net.items():
        d=source['paired'][k+'_minus_ordinary']
        assert n==d['net']==d['won']-d['lost']
        assert abs(d['macro']['pp']-100*n/20480)<1e-10
    if m is None:
        return None
    assert net[m]>0
    return dict(wave=wave,method=m,control='ordinary',updates=1000,entropy=0.,
                start=START,classifier=None if m in ONLINE and m not in BANDS else SAFETY,
                first_seeds=seed_pair(wave),evaluation_seeds=tables(wave),
                order=list(spec.SLATE),net=net[m],all_gains=net,baseline=reference_sha(wave))


def trial_map(p):
    out={}
    for i,s in enumerate(p['first_seeds'],1):
        t=Trial(p['method'],s,p['updates'])
        assert t.entropy==p['entropy'] and t.control.name==p['control']
        out['c'+str(i)]=t.control
        out['m'+str(i)]=t
    return out


def folder_for(root,w):
    return root/'search45'/f'wave{w}'


def prior_paths(root,w):
    """Require four catalogs and four held-out tables for each completed proposal."""
    folder=folder_for(root,w)
    lock=folder/'choice.json'
    prior=json.loads(lock.read_text())
    assert prior['wave']==w and prior['first_seeds']==seed_pair(w)
    assert prior['evaluation_seeds']==tables(w)
    assert prior['start']==START and prior['updates']==1000 and prior['entropy']==0.
    paths=[folder/str(s)/'bank.pt' for s in tables(w)]
    for t in (Trial('ordinary',s,1000) for s in seed_pair(w)):
        paths.extend(t.folder(root/'target20')/f'catalog-{s}.pt' for s in t.seeds)
    assert len(set(paths))==8
    return paths,dict(wave=w,lock=digest(lock),tables=[digest(path) for path in paths])


# Append successful screening locks in actual admission order, regardless of wave number.
# A plan depends on its predecessors only. Never infer a skipped wave from missing files.
ADMITTED=(
    (1,'3ca25cb167822a512ee925a7e86708a31da82e101787ab26549780c2e63bb047'),
    (3,'e70824a0096dcfa35ce74399f3901522922964f92f3e4d39911c9a618b54befb'),
    (4,'738e3e96a244b7986dd17e40c97e806c555a1233f86a36c9d937e4e64b1eca0b'),
    (2,'80ae8d743504d1b9b2f4ca3e477ce4100d418ad4280d1261d0c207442587a22a'),
    (5,'42a2527e6dbb2565e6fec9a4f6e71387081d4ca26fe9fa2516dfee9d702ed7a2'),
    (6,'576d78e1663ccd3a4e41f75f2923ed8ee4224bc4bf65ade62179d8a02fefa002'),
    (30,'395f28e7cc735bd907353ae934fe76c8901f30bd1257de29d1b36c9aa322b426'),
    (7,'5fb9c4706879701f5e67b90e6cd5335ce67ae85e34576099eb1cb99e5108be6f'),
    (8,'0072d61640fe3ab8d87555f7a21007bd9eecfad42576ffbd45bba0341c099df9'),
)


def predecessors(root,wave,admitted=None):
    if admitted is None:
        admitted=ADMITTED
    ids=[w for w,_ in admitted]
    assert ids[0]==1 and len(ids)==len(set(ids))
    assert len({h for _,h in admitted})==len(ids)
    i=ids.index(wave) if wave in ids else len(ids)
    present={int(q.name[4:]) for q in (root/'search45').glob('wave[0-9]*')
             if q.is_dir() and q.name[4:].isdigit()}
    assert set(ids[:i])<=present<=set(ids)|{wave}
    for w,sha in admitted[:i]:
        assert digest(folder_for(root,w)/'choice.json')==sha
    return [dict(wave=w,lock=sha) for w,sha in admitted[1:i]]


def require_prior(root,wave,prior):
    assert prior==predecessors(root,wave)


def history(root,wave,*,prior=None):
    """Verify admissions by lock. Banks can still be in flight during training."""
    paths=initial_refs(root,{'m1':Trial('score',78,1000)})
    before=predecessors(root,wave)
    if prior is not None:
        assert before==prior
    return paths,before


def previous_tables(root,wave,prior):
    """Collect every preceding table before permitting an evaluation."""
    require_prior(root,wave,prior)
    paths=[]
    records=[]
    for item in prior:
        more,r=prior_paths(root,item['wave'])
        assert r['lock']==item['lock'] and len(r['tables'])==8
        paths.extend(more)
        records.append(r)
    return paths,records


def freeze(root,source,wave):
    payload=source.read_bytes()
    data=json.loads(payload)
    p=choose(data,reference(wave),wave)
    if p is None:
        raise ValueError('no positive eligible endpoint')
    spec=protocol(wave)
    rebuilt=spec.repeat_study(root,wave) if 13<=wave<30 else spec.study(root)
    assert data==json.loads(json.dumps(rebuilt,allow_nan=False))
    refs,p['prior']=history(root,wave)
    ts=trial_map(p)
    for t in ts.values():
        assert not (t.folder(root/'target20').exists() or Path(t.stem+'.log').exists())
    p['screen']=hashlib.sha256(payload).hexdigest()
    p['reference_tables']=[digest(path) for path in refs]
    folder=folder_for(root,wave)
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    with (folder/'screen.json').open('xb') as f:
        f.write(payload)
    with (folder/'choice.json').open('x') as f:
        json.dump(p,f,indent=2,allow_nan=False)
    stamp=digest(folder/'choice.json')
    assert locked(root,stamp,wave)[1]==p
    print('SLATE_LOCKED',p['method'],p['net'],stamp)


def locked(root,stamp,wave):
    folder=folder_for(root,wave)
    lock=folder/'choice.json'
    screen=folder/'screen.json'
    assert digest(lock)==stamp
    p=json.loads(lock.read_text())
    assert p['wave']==wave and p['screen']==digest(screen)
    q=choose(json.loads(screen.read_text()),reference(wave),wave)
    assert q is not None
    q.update(prior=p['prior'],reference_tables=p['reference_tables'],screen=p['screen'])
    assert p==q
    require_prior(root,wave,p['prior'])
    if wave in dict(ADMITTED):
        assert dict(ADMITTED)[wave]==stamp
    return folder,p,trial_map(p)


def disjoint(root,p,ts,*,evaluation=True):
    refs,_=history(root,p['wave'],prior=p['prior'])
    catalogs=[t.folder(root/'target20')/f'catalog-{s}.pt'
              for t in (ts['c1'],ts['c2']) for s in t.seeds]
    folders=[folder_for(root,p['wave'])/str(s) for s in p['evaluation_seeds']]
    tests=[f/'bank.pt' for f in folders] if evaluation else []
    for f in tests:
        assert digest(f)==f.with_suffix('.sha').read_text().strip()
    more,archive=previous_tables(root,p['wave'],p['prior'])
    row=distinct(load(root/'validation8741/bank.pt')['info'],refs+more,catalogs,tests)
    expected=p['reference_tables']+[h for r in archive for h in r['tables']]
    assert row['reference_tables']==expected
    row['previous']=archive
    path=folder_for(root,p['wave'])/'additional.json'
    saved=dict(choice=digest(path.parent/'choice.json'),previous=archive,training=row['training_tables'])
    if not evaluation and not path.exists():
        with path.open('x') as f:
            json.dump(saved,f,indent=2)
    assert json.loads(path.read_text())==saved
    row['additional']=digest(path)
    assert row['new_training_states']==32768 and row['new_states']==len(tests)*8192
    return row


def host_log(lines,s,k,sha,stamp,bank,record,summary):
    tag=f'test45-{s}-{k}'
    h=[v for v in lines if v.startswith('HOST_TEST ')]
    assert len(h)==1
    job=Path(h[0].split()[-1])
    path_check(job,tag,JOBS)
    gpu=int(h[0].split()[3])
    assert 0<=gpu<8
    exact(lines,'HOST_TEST',f'HOST_TEST {s} {k} {gpu} {LAB} {EVALUATOR} {sha} {job}')
    exact(lines,'TEST_FILES',f'TEST_FILES {s} {k} {bank} {record} {summary}')
    exact(lines,'TEST_VERIFIED',f'TEST_VERIFIED {s} {k} {stamp}')
    assert sum(row.startswith('EVAL_DONE 2560 ') for row in lines)==8
    return gpu


def host_check(root,stamp,p,trials,details,records):
    """Check workers, placement, all paired start records and per-evaluation provenance."""
    train={}
    seen=set()
    for label,t in trials.items():
        path=Path(t.stem+'.log')
        lines=path.read_text().splitlines()
        header=[l for l in lines if l.startswith('HOST_RUN ')]
        assert len(header)==1
        gpu=int(header[0].split()[2])
        base=header[0].split()[-1]
        assert len(base)==40 and set(base)<=set('abcdef0123456789')
        assert gpu in (0,2,4,6)
        provenance(lines,t,gpu=gpu,base=base)
        assert details[label]==json.loads(Path(t.stem+'.json').read_text())
        assert details[label]['log']==digest(path)
        train[label]=dict(gpu=gpu,code=base)
        seen.add(base)
    assert len(seen)==1
    for i in ('1','2'):
        file=Path('stage-'+trials['m'+i].stem+'.json')
        check_stage(json.loads(file.read_text()),details['c'+i],details['m'+i])
        train['m'+i]['stage']=digest(file)
    folder=folder_for(root,p['wave'])
    logs=[]
    assert len(records)==4
    for s,data in zip(p['evaluation_seeds'],records,strict=True):
        assert data['seed']==s
        f=folder/str(s)
        bank=digest(f/'bank.pt')
        assert bank==data['bank']
        test={}
        for label,m in data['models'].items():
            path=Path(f'test45-{s}-{label}.log')
            raw=digest(f/(label+'.json'))
            summary=digest(f/(label+'-summary.json'))
            assert raw==m['record']
            sha=START if label=='start' else details[label]['model']['sha']
            assert sha==m['sha']
            gpu=host_log(path.read_text().splitlines(),s,label,sha,stamp,bank,raw,summary)
            test[label]=dict(log=digest(path),gpu=gpu,summary=summary)
        for i in ('1','2'):
            assert test['m'+i]['gpu']==test['c'+i]['gpu']
        logs.append(test)
    return dict(training=train,tests=logs)


def run(root,stamp,wave):
    folder,p,trials=locked(root,stamp,wave)
    models,details=trained(root,trials)
    checks=disjoint(root,p,trials)
    records=[]
    samples=[]
    slots=[]
    for s in p['evaluation_seeds']:
        sample,y,key=audit(folder/str(s),s,models)
        records.append(sample)
        samples.append(y)
        slots.append(key)
    matrix={k:np.stack([r[k] for r in samples]) for k in models}
    result=confirmation(matrix,np.stack(slots))
    host=host_check(root,stamp,p,trials,json.loads(json.dumps(details)),records)
    return dict(tasks=list(TASKS),lock=stamp,plan=p,disjoint=checks,training=details,
                evaluations=records,result=result,host=host)


if __name__=='__main__':
    root=Path(sys.argv[1])
    cmd=sys.argv[2]
    w=int(sys.argv[3])
    if cmd=='freeze':
        freeze(root,Path(sys.argv[4]),w)
    elif cmd=='score':
        print(json.dumps(run(root,sys.argv[4],w),allow_nan=False,indent=2))
    elif cmd in ('training','test'):
        _,p,ts=locked(root,sys.argv[4],w)
        r=disjoint(root,p,ts,evaluation=cmd=='test')
        print('EXACT_DISJOINT',len(r['reference_tables']),r['distinct_reference_states'],
              r['new_training_states'],r['new_states'])
    else:
        raise ValueError(cmd)

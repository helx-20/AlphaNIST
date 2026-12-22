"""Synthetic ties and incompatible screens. No evaluation outcomes from a held-out test."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

from slate_confirm import BASELINE,Trial,choose,protocol,tables,seed_pair,trial_map,host_log
from state_risk import digest
from slate_confirm import reference_sha
from slate_confirm import predecessors,require_prior,previous_tables,ADMITTED


def reject(fn):
    try:
        fn()
    except (AssertionError,KeyError,ValueError):
        return
    raise AssertionError('accepted inconsistent plan')


def fake(base,w):
    spec=protocol(w)
    data=deepcopy(base)
    data.setdefault('paired',{})
    from five import TASKS
    data.setdefault('tasks',list(TASKS))
    data.update(order=list(spec.SLATE),selection_only=True,baseline=reference_sha(w))
    data['training']={'ordinary':data['training']['ordinary']}
    m=data['evaluation']['models']
    data['evaluation']['models']=m={'ordinary':m['ordinary'],'start':m['start']}
    for k in spec.SLATE:
        a=data['training'][k]=deepcopy(data['training']['ordinary'])
        a['stem']=Trial(k,66,1000).stem
        m[k]=deepcopy(m['ordinary'])
        m[k]['success']+=1
        m[k]['by_task'][0]+=1
        data['paired'][k+'_minus_ordinary']=dict(won=9,lost=8,net=1,macro=dict(pp=100/20480))
    data['reports']={k:'a'*64 for k in data['training']}
    data['net']={k:1 for k in spec.SLATE}
    data['nomination']=spec.SLATE[0]
    return data


def test_paired(w):
    from paired_jobs import resolve,fingerprint
    from test_paired_development import example
    from search_trial import SAFETY
    from light_split import schedule
    from temporal_rank import TIMED
    from slate_confirm import reference
    from survival_returns import CORRECTED
    cfg=resolve(w)
    a,b=cfg['order']
    if w==13:
        assert cfg['order']==list(TIMED)==['softtime','producttime']
        assert all(schedule(name)==(8,50) for name in cfg['order'])
    elif w==14:
        assert cfg['order']==list(CORRECTED)==['retainbroad','retainmean']
        assert schedule(a)==(8,50) and schedule(b)==(8,100)
    elif w==15:
        from protected_pool import PROTECTED,RETAINED
        assert cfg['order']==list(PROTECTED)==['protect','protectret']
        assert a not in RETAINED and b in RETAINED
        assert schedule(a)==schedule(b)==(8,50)
    elif w==16:
        from reset_strata import STRATA
        from online_starts import options
        assert cfg['order']==list(STRATA)==['strata','stratarisk']
        assert options(a)==(0.,9600) and options(b)==(.5,9600)
    elif w==17:
        from slot_prior import LONG_PRIORS
        from online_starts import options
        assert cfg['order']==list(LONG_PRIORS)==['weaklong','celllong']
        assert options(a)==options(b)==(.5,28800)
    from paired_development import reference as frozen
    old=frozen(Path(__file__).parent/'confirmVariants52.json')
    with patch('paired_groups.reference',return_value=old):
        assert reference(w)==old
    assert reference_sha(w)==cfg['baseline']!=BASELINE
    d=example(old,cfg['order'])
    d['wave']=w
    host=d['host']=dict(code=cfg['code'],plan=fingerprint(cfg),training={},tests=[{} for _ in range(4)])
    for i,(k,v) in enumerate(cfg['jobs'].items()):
        host['training'][k]=dict(gpu=v['training_gpu'],stage=f'{i:064x}')
        for j,g in enumerate(v['evaluation_gpus']):
            host['tests'][j][k]=dict(gpu=g,log=f'{8+4*i+j:064x}',summary='f'*64)
    output=choose(d,old,w)
    assert output['classifier']==(None if w in (16,17) else SAFETY) and output['development']==cfg
    assert output['first_seeds']==[66+4*w,68+4*w] and output['evaluation_seeds']==tables(w)
    assert output['method']==a and output['net']==27
    assert trial_map(output)['m2'].stem==Trial(a,68+4*w,1000).stem
    reject(lambda:choose(dict(d,nomination=b),old,w))
    reject(lambda:choose(dict(d,wave=12),old,w))
    reject(lambda:choose(dict(d,order=cfg['order'][::-1]),old,w))
    reject(lambda:choose(dict(d,host=dict(host,code='0'*40)),old,w))
    reject(lambda:protocol(30))
    print('PAIRED_SLATE_OK')


def test():
    for w in (13,14,15,16,17):
        test_paired(w)
    f=Path(__file__).parent/'parallelStudy.json'
    assert digest(f)==BASELINE
    base=json.loads(f.read_text())
    assert seed_pair(2)==[74,76] and seed_pair(3)==[78,80]
    assert tables(4)==[2454000,2454100,2454200,2454300]
    parallel=base
    for w in (4,5,6,7,8,9,10,11,12):
        base=parallel
        if w in (8,11):
            original=f.parent/'historyScreen.json'
            assert digest(original)==reference_sha(8)!=BASELINE
            base=protocol(8).baseline(json.loads(original.read_text()))
            reject(lambda:choose(fake(base,w),parallel,w))
            reject(lambda:choose(dict(fake(base,w),baseline=BASELINE),base,w))
        spec=protocol(w)
        d=fake(base,w)
        plan=choose(d,base,w)
        t=trial_map(plan)
        from search_trial import SAFETY
        if w in (9,11):
            for name in spec.SLATE:
                v=deepcopy(d)
                v['nomination']=name
                v['evaluation']['models'][name]['by_task'][0]+=1
                v['evaluation']['models'][name]['success']+=1
                v['net'][name]=2
                v['paired'][name+'_minus_ordinary']=dict(net=2,won=9,lost=7,macro=dict(pp=200/20480))
                assert choose(v,base,w)['classifier']==SAFETY
        if w in (6,8,10,12):
            assert plan['classifier'] is None
        assert plan['method']==spec.SLATE[0] and t['m2'].name==plan['method']
        assert list(t['c1'].seeds+t['m2'].seeds)==list(range(spec.SEEDS[0],spec.SEEDS[0]+4))
        reject(lambda:choose(dict(d,nomination=spec.SLATE[1]),base,w))
        reject(lambda:choose(dict(d,order=list(reversed(d['order']))),base,w))
        reject(lambda:choose(dict(d,baseline='b'*64),base,w))
        wrong=deepcopy(d)
        wrong['evaluation']['models']['ordinary']['record']='c'*64
        reject(lambda:choose(wrong,base,w))
        bad=deepcopy(d)
        bad['training'][plan['method']]['ranks'][1]['seed']=99
        reject(lambda:choose(bad,base,w))
        reject(lambda:choose(d,base,9-w))
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        paths=[root/'search45'/('wave'+str(w))/'choice.json' for w in (1,3,4,2)]
        for p in paths[:2]:
            p.parent.mkdir(parents=True)
            p.write_text(p.parent.name)
        order=[(1,digest(paths[0])),(3,digest(paths[1]))]
        assert predecessors(root,4,order)==[dict(wave=3,lock=order[1][1])]
        paths[2].parent.mkdir()
        paths[2].write_text('wave4')
        order.append((4,digest(paths[2])))
        paths[3].parent.mkdir()
        reject(lambda:predecessors(root,4,order))
        paths[3].write_text('wave2')
        order.append((2,digest(paths[3])))
        assert [r['wave'] for r in predecessors(root,4,order)]==[3]
        assert [r['wave'] for r in predecessors(root,2,order)]==[3,4]
        paths[1].write_text('tampered')
        reject(lambda:predecessors(root,4,order))
        paths[1].unlink()
        paths[1].parent.rmdir()
        reject(lambda:predecessors(root,4,order))
    with TemporaryDirectory() as tmp,patch('slate_confirm.ADMITTED',ADMITTED[:2]):
        root=Path(tmp)
        for w,name in [(1,'choice45'),(3,'choiceScore49')]:
            p=root/'search45'/('wave'+str(w))/'choice.json'
            p.parent.mkdir(parents=True)
            p.write_bytes((f.parent/(name+'.json')).read_bytes())
        assert dict(ADMITTED)[3]==digest(p)
        prior=[dict(wave=3,lock=digest(p))]
        require_prior(root,4,prior)
        reject(lambda:require_prior(root,4,[]))
        try:
            previous_tables(root,4,prior)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError('missing banks accepted')
    reject(lambda:host_log([],0,'m1','','','','',''))
    print('SLATE_CONFIRM_OK')


if __name__=='__main__':
    test()

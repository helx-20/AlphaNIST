"""Run 31. One additional replication for the first passing group in 8..17."""
import json
from pathlib import Path
import sys

import numpy as np

import slate_confirm as slate
from extra_confirm import result_line
from five import TASKS
from search_scoring import audit,confirmation,decide
from state_risk import digest


REPEAT=31
# Pin the exact published report of each non-nominating group before advancing.
SKIPPED={
}
FILES={i:(name+'Study.json','confirm'+name.capitalize()+'53.json')
       for i,name in enumerate(('prior','band','mix','cap','tilt','timing','retain',
                                'protect','strata','strength'),8)}


def triggers(rows,prior):
    """Use numeric screening order for eligibility, actual registration order for tables."""
    assert rows and [r['wave'] for r in rows]==list(range(8,8+len(rows)))
    assert len(rows)<=len(FILES)
    log=[(p['wave'],p['lock']) for p in prior]
    assert len({w for w,_ in log})==len(log) and REPEAT not in dict(log)
    assert [w for w,_ in log[:7]]==[3,4,2,5,6,30,7]
    new=[(r['wave'],r['lock']) for r in rows if r['method'] is not None]
    assert new==log[7:] and new
    for r in rows:
        if r['method'] is None:
            assert r['development'] and r['passed'] is False and 'lock' not in r
        else:
            assert r['passed'] is decide(r['net'],r['interval'])
    assert [r['passed'] for r in rows]==[False]*(len(rows)-1)+[True]
    return dict(screened=len(rows),tested=len(new),passed=1,among_possible=len(FILES))


def collect(root,until,prior,*,replay=False):
    """A rejection requires a complete original report. Missing files stop processing."""
    assert until in FILES
    admitted={q['wave']:q['lock'] for q in prior}
    records=[]
    for w in range(8,until+1):
        dev,proof=FILES[w]
        folder=slate.folder_for(root,w)
        screen=folder/'screen.json' if w in admitted else Path(dev)
        src=json.loads(screen.read_bytes())
        chosen=slate.choose(src,slate.reference(w),w)
        info=dict(wave=w,development=digest(screen),development_file=dev)
        if chosen is None:
            assert w not in admitted and src['nomination'] is None
            assert SKIPPED.get(w)==info['development']
            records.append(dict(**info,method=None,passed=False))
            continue
        assert w not in SKIPPED
        stamp=admitted[w]
        lock=folder/'choice.json'
        assert digest(lock)==stamp
        p=json.loads(lock.read_bytes())
        count=next(i for i,x in enumerate(prior) if x['wave']==w)
        chosen.update(prior=prior[:count],screen=info['development'],reference_tables=p['reference_tables'])
        assert chosen==p
        file=Path(proof)
        data=json.loads(file.read_bytes())
        assert data['plan']==p
        summary=result_line(data,w,stamp)
        if replay:
            checked=slate.run(root,stamp,w)
            assert json.loads(json.dumps(checked,allow_nan=False))==data
        records.append(dict(**summary,development=info['development'],development_file=dev,
                            file=proof,sha=digest(file)))
    counts=triggers(records,prior)
    return records,counts


def derive(root,until,*,replay=False):
    refs,prior=slate.history(root,REPEAT)
    records,counts=collect(root,until,prior,replay=replay)
    last=records[-1]
    primary=Path(last['file'])
    assert digest(primary)==last['sha']
    source=json.loads(primary.read_bytes())
    original=source['plan']
    jobs=source['host']['training']
    assert set(jobs)=={'c1','m1','c2','m2'}
    assert {v['gpu'] for v in jobs.values()}=={0,2,4,6}
    code={v['code'] for v in jobs.values()}
    assert len(code)==1 and original['method']==last['method']
    return dict(original,wave=REPEAT,first_seeds=slate.seed_pair(REPEAT),
                evaluation_seeds=slate.tables(REPEAT),screen=last['sha'],
                prior=prior,reference_tables=[digest(path) for path in refs],
                repeat_of=until,primary_lock=last['lock'],completed=records,
                training_code=next(iter(code)),counts=counts)


def candidate(root,stamp,wave):
    assert wave==REPEAT and dict(slate.ADMITTED).get(wave,stamp)==stamp
    folder=slate.folder_for(root,wave)
    plan=folder/'choice.json'
    assert digest(plan)==stamp
    p=json.loads(plan.read_bytes())
    assert p['screen']==digest(folder/'screen.json')
    assert p==derive(root,p['repeat_of'])
    return folder,p,slate.trial_map(p)


def freeze(root,until):
    assert REPEAT not in dict(slate.ADMITTED)
    p=derive(root,until,replay=True)
    for trial in slate.trial_map(p).values():
        assert not trial.folder(root/'target20').exists()
        assert not Path(trial.stem+'.log').exists()
    folder=slate.folder_for(root,REPEAT)
    folder.mkdir(mode=0o700,exist_ok=False)
    with (folder/'screen.json').open('xb') as f:
        f.write(Path(p['completed'][-1]['file']).read_bytes())
    with (folder/'choice.json').open('x') as f:
        json.dump(p,f,allow_nan=False,indent=2)
    stamp=digest(folder/'choice.json')
    assert candidate(root,stamp,REPEAT)[1]==p
    print('SECOND_LOCKED',p['method'],p['repeat_of'],stamp)


def locked(root,stamp,wave):
    assert wave==REPEAT and stamp and dict(slate.ADMITTED).get(wave)==stamp
    return candidate(root,stamp,wave)


def run(root,stamp,wave):
    folder,p,trials=locked(root,stamp,wave)
    models,details=slate.trained(root,trials)
    checks=slate.disjoint(root,p,trials)
    outcomes=[audit(folder/str(s),s,models) for s in p['evaluation_seeds']]
    records,samples,slots=zip(*outcomes)
    matrix={k:np.stack([r[k] for r in samples]) for k in models}
    result=confirmation(matrix,np.stack(slots))
    host=slate.host_check(root,stamp,p,trials,json.loads(json.dumps(details)),records)
    assert {x['code'] for x in host['training'].values()}=={p['training_code']}
    return dict(tasks=list(TASKS),lock=stamp,plan=p,disjoint=checks,training=details,
                evaluations=list(records),result=result,host=host)


if __name__=='__main__':
    r,cmd,w=Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])
    assert w==REPEAT and len(sys.argv)==5
    if cmd=='freeze':
        freeze(r,int(sys.argv[4]))
    elif cmd=='score':
        print(json.dumps(run(r,sys.argv[4],w),allow_nan=False,indent=2))
    elif cmd in ('training','test'):
        _,q,jobs=locked(r,sys.argv[4],w)
        report=slate.disjoint(r,q,jobs,evaluation=cmd=='test')
        print('EXACT_DISJOINT',len(report['reference_tables']),report['distinct_reference_states'],
              report['new_training_states'],report['new_states'])
    else:
        raise ValueError(cmd)

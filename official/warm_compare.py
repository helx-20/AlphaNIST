"""Audit ordinary warm-started PPO against the direct switch and the original objective."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from actor_audit import rates
from failure_report import report
from failure_compare import KEYS,durations,cutoff_changes,windows,match_training
from five import TASKS
from joint_compare import verified
from light_curve import details
from matched import audit,compare,sha
from paired_causes import validation
from value_check import check_table
from warm_replay import BASE,banks,catalog


CASES=dict(start=KEYS['start'],original=KEYS['old_control'],direct=KEYS['control'],
           warm='WarmControlStableA-54000')


def spread(path,n):
    data=torch.load(path,map_location='cpu',weights_only=False)
    actor=data['actor_state_dict']
    assert int(actor['obs_normalizer.count'])==8388739072+262144*n
    assert data['iter']==53000+n and path.name==f'model_{53000+n}.pt'
    std=actor['distribution.std_param'].flatten().double()
    assert std.shape==(8,) and torch.isfinite(std).all() and std.min()>0
    return dict(sha=sha(path),updates=n,arm_std=float(std[:7].mean()),gripper_std=float(std[-1]),
                std=std.tolist(),entropy=float(torch.distributions.Normal(torch.zeros_like(std),std).entropy().sum()))


def resolved(label):
    if label=='start':
        return Path(Path('stable.path').read_text().strip())
    return Path(CASES[label].split('-')[0]+'.log')


def history(label,count):
    log=resolved(label)
    assert count in range(200,1001,200)
    checkpoints=[]
    for step in range(200,count+1,200):
        path=verified(log,53000+step)
        checkpoints.append(spread(path,step))
    lr=None
    if count==1000:
        last=torch.load(path,map_location='cpu',weights_only=False)['optimizer_state_dict']
        lr=rates(log.read_text().splitlines(),count,last['param_groups'][0]['lr'])
    return dict(points=checkpoints,post_update_learning_rate=lr)


def prefix(warm,direct):
    """Matched sampling and PPO budgets. Only the initial value calculation can differ."""
    assert warm['start']==direct['start']==BASE and warm['model']!=direct['model']
    assert warm['initial_lr']==direct['initial_lr']
    assert warm['updates']==direct['updates']==1000 and warm['steps']==direct['steps']==262144000
    assert warm['solver_faults']==direct['solver_faults']==0 and warm['optimizer']==direct['optimizer']
    for a,b in zip(warm['exposure']['ranks'],direct['exposure']['ranks'],strict=True):
        for key in ('seed','bank','material','initial'):
            assert a[key]==b[key]
    # The first rollout occurs while the actor is still identical. Different
    # GPU execution orders may affect threshold crossings, so report both.
    def first(run):
        d=run['objective']['cumulative']
        return d.get(32,d.get('32'))
    a,b=first(warm),first(direct)
    assert a is not None and b is not None
    return dict(warm=a,direct=b,equal=a==b)


def evaluate(bank,labels):
    assert labels in (('start','original','direct'),tuple(CASES))
    keys=[CASES[s] for s in labels]
    paths=[resolved('start')]+[verified(resolved(s),54000) for s in labels[1:]]
    assert sha(paths[0])==BASE
    digest,stats,ys,slots=audit(bank,paths,keys)
    original=json.loads(Path(__file__).with_name('failureComparison.json').read_text())
    assert original['bank']==digest
    for tag in keys[:3]:
        assert stats[tag]==original['stats'][tag]
    runs={}
    progress={}
    probes={}
    lengths={}
    for label,tag,model,ok in zip(labels,keys,paths,ys,strict=True):
        if label=='start':
            meta=spread(model,0)
        else:
            progress[label]=history(label,1000)
            meta=progress[label]['points'][-1]
        blob=bank/(tag+'.json')
        rows=json.loads(blob.read_text())['trials']
        out=details(rows,stats[tag],meta,ok)
        out.update(validation_sha=sha(blob),key=tag)
        age=np.asarray([row['length'] for row in rows]).reshape(8,5,512).transpose(1,0,2).reshape(5,-1)
        out['completion']=durations(age,ok)
        lengths[label]=age
        runs[label]=out
        if label in ('direct','warm'):
            probes[label]=check_table(rows,out['completion'])
            if label=='direct':
                saved=json.loads(Path(__file__).with_name('valueCheck.json').read_text())['models']['control']
                assert saved['validation_sha']==out['validation_sha'] and saved['ages']==probes['direct']['ages']
    pairs={}
    cut={}
    for i,label in enumerate(labels):
        for j,old in enumerate(labels[:i]):
            name=label+'_minus_'+old
            pair=compare(ys[j],ys[i],slots)
            pairs[name]=pair
            assert abs(pair['macro']['pp']-100*(runs[label]['success']-runs[old]['success'])/20480)<1.e-10
            if label=='warm':
                cut[name]=cutoff_changes(lengths[old],lengths[label],ys[j],ys[i],slots)
    assert pairs['direct_minus_original']==original['pairs']['control_minus_old_control']
    causes=validation(bank,keys,labels,ys,slots,pairs)
    return dict(bank=digest,tasks=list(TASKS),models=runs,paired=pairs,cutoffs=cut,
                causes=causes,policy=progress,critic=probes)


def diagnostics(count=10):
    """Pool collector moments first. Keep the rounded rank-zero console series separate."""
    from warm_monitor import read
    assert 1<=count<=10
    warm=resolved('warm').read_text().splitlines()
    trace=[line for line in warm if line.startswith('WARM_TRACE ') and
           json.loads(line.split(' ',1)[1])['update']<=count*100]
    rows=read(trace,count)
    for name in ['original','direct','warm']:
        lines=warm if name=='warm' else resolved(name).read_text().splitlines()
        assert name=='warm' or not any(x.startswith('WARM_TRACE ') for x in lines)
        console=np.array([float(s.split()[-1]) for s in lines if 'Mean value loss:' in s])
        assert len(console)>=count*100 and np.isfinite(console).all()
        for i,row in enumerate(rows):
            row.setdefault('printed_value_loss',{})[name]=float(console[i*100:(i+1)*100].mean())
    return rows


def run(root):
    target=root/'target20'
    fresh=(target/'valueReplay/fit/fresh.json').exists()
    banks(root,fresh=fresh)
    here=Path(__file__).parent
    old=json.loads((here/'jointComparison.json').read_text())
    base=json.loads((here/'target20.json').read_text())
    warm=report(target,'control',1000,warm=True)
    direct=report(target,'control',1000)
    match_training('control',warm,base,old)
    smoke=report(target,'control',36,warm=True)
    assert smoke['warm']==warm['warm'] and smoke['steps']==9437184
    d=evaluate(root/'validation8741',tuple(CASES))
    for name,ref in [('direct',direct),('warm',warm)]:
        assert d['models'][name]['telemetry']['sha']==ref['model']
        task=windows(resolved(name),ref)
        for k in ('done','safety','timeout','clean','steps','simultaneous'):
            assert task['all'][k]==ref['objective']['total'][k]
        d['policy'][name]['rollouts']=task
    d['monitor']=diagnostics()
    assert sum(r['actions'] for r in d['monitor'])==warm['steps']
    for point,r in zip(d['policy']['warm']['points'],d['monitor'][1::2],strict=True):
        assert point['updates']==r['update']
        for field in ('arm_std','gripper_std'):
            assert abs(point[field]-r[field])<1.e-10
    prior=json.loads((target/'valueReplay/fit/check.json').read_text())
    check=json.loads((target/'valueReplay/fit/fresh.json').read_text()) if fresh else prior
    dev=json.loads((target/'valueReplay/fit/development.json').read_text())
    assert check['gate']['passed'] and check['selected']==dev['selected']==warm['warm']['variant']
    samples=dev['train']+dev['development']+[prior['sample']]
    if fresh:
        assert not prior['gate']['passed'] and check['first_check']==sha(target/'valueReplay/fit/check.json')
        samples.append(check['sample'])
    for record in samples:
        stream=record['stream']
        assert sha(catalog(root,stream['rank']))==stream['catalog']
        assert record['index']==sha(target/'valueReplay'/f"live-{stream['rank']}"/'index.pt')
    d.update(warm=warm,initial_rollout=prefix(warm,direct),
             smoke={key:smoke[key] for key in ('model','optimizer','objective','steps','warm')})
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    result=run(Path(sys.argv[1]))
    print(json.dumps(result,indent=2,allow_nan=False))
